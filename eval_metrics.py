"""Memory-conscious WHU-MARS AS-ReID and 3x3 modality evaluation."""

from __future__ import absolute_import, print_function

import numpy as np
import torch
import torch.nn.functional as F


MODALITY_NAMES = {1: "RGB", 2: "NIR", 3: "TIR"}


def _evaluate_ranked_indices(indices, q_pids, g_pids, q_camids, g_camids,
                             max_rank=50):
    cmcs, average_precisions, inverse_negative_precisions = [], [], []
    for query_index, order in enumerate(indices):
        # WHU AS-ReID excludes every gallery image from the query camera.
        keep = g_camids[order] != q_camids[query_index]
        matches = (g_pids[order] == q_pids[query_index])[keep].astype(np.int32)
        if not np.any(matches):
            continue
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        padded = np.zeros(max_rank, dtype=np.float32)
        upto = min(max_rank, len(cmc))
        padded[:upto] = cmc[:upto]
        if upto and upto < max_rank:
            padded[upto:] = cmc[upto - 1]
        cmcs.append(padded)

        relevant = matches.sum()
        precision = matches.cumsum() / (np.arange(len(matches)) + 1.0)
        average_precisions.append(float((precision * matches).sum() / relevant))
        last_relevant = np.flatnonzero(matches)[-1]
        inverse_negative_precisions.append(float(relevant / (last_relevant + 1.0)))
    if not cmcs:
        raise RuntimeError("No valid query has a cross-camera positive in the gallery")
    return (
        np.asarray(cmcs).mean(axis=0),
        float(np.mean(average_precisions)),
        float(np.mean(inverse_negative_precisions)),
        len(cmcs),
    )


def evaluate_reid(qf, gf, q_pids, g_pids, q_camids, g_camids,
                  max_rank=50, query_chunk=128):
    """Evaluate normalized features without materializing the full distance matrix."""
    qf = F.normalize(torch.as_tensor(qf, dtype=torch.float32), dim=1)
    gf = F.normalize(torch.as_tensor(gf, dtype=torch.float32), dim=1)
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_camids = np.asarray(q_camids)
    g_camids = np.asarray(g_camids)
    if len(qf) != len(q_pids) or len(gf) != len(g_pids):
        raise ValueError("Feature and metadata counts do not match")
    gf_t = gf.t().contiguous()
    cmc_sum = np.zeros(max_rank, dtype=np.float64)
    ap_sum = inp_sum = 0.0
    valid_queries = 0
    for start in range(0, len(qf), query_chunk):
        similarities = torch.mm(qf[start:start + query_chunk], gf_t)
        ranked = torch.argsort(similarities, dim=1, descending=True).cpu().numpy()
        try:
            partial = _evaluate_ranked_indices(
                ranked, q_pids[start:start + len(ranked)], g_pids,
                q_camids[start:start + len(ranked)], g_camids,
                max_rank=max_rank
            )
        except RuntimeError:
            # A chunk may contain no valid query even when the full protocol
            # does.  It contributes zero observations rather than terminating.
            continue
        cmc_sum += partial[0] * partial[3]
        ap_sum += partial[1] * partial[3]
        inp_sum += partial[2] * partial[3]
        valid_queries += partial[3]
    if valid_queries == 0:
        raise RuntimeError("No valid query has a cross-camera positive in the gallery")
    return (cmc_sum / valid_queries, ap_sum / valid_queries,
            inp_sum / valid_queries, valid_queries)


def evaluate_whu(qf, gf, q_pids, g_pids, q_camids, g_camids,
                 q_modids, g_modids, max_rank=50, query_chunk=128,
                 print_fn=print):
    overall = evaluate_reid(
        qf, gf, q_pids, g_pids, q_camids, g_camids,
        max_rank=max_rank, query_chunk=query_chunk
    )
    print_fn(
        "Overall AS-ReID: Rank-1 {:.2%}, Rank-5 {:.2%}, Rank-10 {:.2%}, "
        "mAP {:.2%}, mINP {:.2%} (valid queries {})".format(
            overall[0][0], overall[0][4], overall[0][9], overall[1],
            overall[2], overall[3]
        )
    )
    q_pids, g_pids = np.asarray(q_pids), np.asarray(g_pids)
    q_camids, g_camids = np.asarray(q_camids), np.asarray(g_camids)
    q_modids, g_modids = np.asarray(q_modids), np.asarray(g_modids)
    qf, gf = torch.as_tensor(qf), torch.as_tensor(gf)
    pairs = {}
    for query_modality in (1, 2, 3):
        for gallery_modality in (1, 2, 3):
            q_index = np.flatnonzero(q_modids == query_modality)
            g_index = np.flatnonzero(g_modids == gallery_modality)
            if not len(q_index) or not len(g_index):
                raise RuntimeError("Empty modality pair {}->{}".format(
                    MODALITY_NAMES[query_modality], MODALITY_NAMES[gallery_modality]
                ))
            result = evaluate_reid(
                qf[q_index], gf[g_index], q_pids[q_index], g_pids[g_index],
                q_camids[q_index], g_camids[g_index], max_rank=max_rank,
                query_chunk=query_chunk
            )
            pairs[(query_modality, gallery_modality)] = result
            print_fn("{} -> {}: Rank-1 {:.2%}, mAP {:.2%}, mINP {:.2%} "
                     "(valid queries {})".format(
                MODALITY_NAMES[query_modality], MODALITY_NAMES[gallery_modality],
                result[0][0], result[1], result[2], result[3]
            ))

    # WHU-MARS cameras c1-c5 are ground and c6-c7 are aerial.  Camera IDs
    # have already been converted to zero based by data_manager.py.
    platform_pairs = {}
    platform_definitions = {
        "A->G": (q_camids >= 5, g_camids < 5),
        "G->A": (q_camids < 5, g_camids >= 5),
    }
    for name, (query_mask, gallery_mask) in platform_definitions.items():
        q_index = np.flatnonzero(query_mask)
        g_index = np.flatnonzero(gallery_mask)
        if not len(q_index) or not len(g_index):
            raise RuntimeError("Empty WHU platform protocol {}".format(name))
        result = evaluate_reid(
            qf[q_index], gf[g_index], q_pids[q_index], g_pids[g_index],
            q_camids[q_index], g_camids[g_index], max_rank=max_rank,
            query_chunk=query_chunk
        )
        platform_pairs[name] = result
        print_fn("{} (all RGB/NIR/TIR): Rank-1 {:.2%}, Rank-10 {:.2%}, "
                 "mAP {:.2%}, mINP {:.2%} (valid queries {})".format(
            name, result[0][0], result[0][9], result[1], result[2], result[3]
        ))
    return overall, pairs, platform_pairs
