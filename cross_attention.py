import os
import math
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_dct as dct
from tqdm import tqdm
from collections import defaultdict

# ================================================================
# CONFIG
# ================================================================
DEVICE          = "cuda" if torch.cuda.is_available() else \
                  "mps"  if torch.backends.mps.is_available() else "cpu"

EMBEDDING_DIM   = 64
KNN_K           = 10
UU_KNN_K        = 10
MM_IMAGE_WEIGHT = 0.2
DROPOUT         = 0
DECAY_BASE      = 0.9
DECAY_WEIGHT    = 0.5
REG_WEIGHT      = 1e-4
LR              = 1e-3
EPOCHS          = 1000      # yaml: epochs: 1000
BATCH_SIZE      = 2048      # yaml: train_batch_size: 2048
N_NEG           = 1         # yaml: training_neg_sample_num: 1
PATIENCE        = 20        # yaml: stopping_step: 20
VAL_EVERY       = 1         # yaml: eval_step: 1
SEED            = 999       # yaml: seed: [999]

# Profile regularization — annealed
PROFILE_REG_WEIGHT_INIT   = 0.1
PROFILE_REG_WEIGHT_FINAL  = 0.001
PROFILE_REG_ANNEAL_EPOCHS = 300

# Sampled softmax auxiliary loss weight
SOFTMAX_LOSS_WEIGHT = 0.2

# Cross-attention scoring weight — starts conservative, let it grow via gradients
CA_ALPHA_INIT = 0.1

# Batch size for all-pairs CA inference — tune down if GPU OOM
CA_INFER_BATCH = 256

BASE = "./"


# ================================================================
# 1. LOAD DATA
# ================================================================
def load_data():
    """
    yaml: inter_splitting_label: 'x_label'
          USER_ID_FIELD: user_id:token
          ITEM_ID_FIELD: item_id:token

    Strip RecBole ':type' column suffixes and normalise names.
    n_users / n_items from max(ID)+1, matching the original:
        self.user_num = int(max(df[uid_field])) + 1
        self.item_num = int(max(df[iid_field])) + 1
    No n-core filtering: baby.inter is already pre-processed.
    """
    print("Loading data...")
    inter        = pd.read_csv(f"{BASE}/clothing.inter", sep="\t")
    text_feat    = np.load(f"{BASE}/text_feat.npy")
    image_feat   = np.load(f"{BASE}/image_feat.npy")
    profile_feat = np.load(f"{BASE}/user_profile_feat.npy")   # (M, 768)

    # Strip RecBole ':type' suffixes from column headers
    inter.columns = [c.split(":")[0] for c in inter.columns]

    uid_col = next(c for c in inter.columns if "user" in c.lower())
    iid_col = next(c for c in inter.columns if "item" in c.lower())
    lbl_col = next(c for c in inter.columns if "label" in c.lower())
    inter = inter.rename(columns={uid_col: "userID", iid_col: "itemID",
                                  lbl_col: "x_label"})

    n_users = int(inter["userID"].max()) + 1
    n_items = int(inter["itemID"].max()) + 1

    print(f"Interactions: {len(inter)}  Users: {n_users}  Items: {n_items}  "
          f"Profile dim: {profile_feat.shape[1]}")
    return inter, n_users, n_items, image_feat, text_feat, profile_feat


# ================================================================
# 2. SPLIT BY x_label COLUMN
#    yaml: inter_splitting_label: 'x_label'
#    x_label == 0 → training
#    x_label == 1 → validation   (one item per user)
#    x_label == 2 → test         (one item per user)
#
#    yaml: filter_out_cod_start_users: True
#    Cold-start users (no training interactions) excluded from eval.
# ================================================================
def x_label_split(inter):
    train_df  = inter[inter["x_label"] == 0][["userID", "itemID"]].copy()
    val_rows  = inter[inter["x_label"] == 1][["userID", "itemID"]]
    test_rows = inter[inter["x_label"] == 2][["userID", "itemID"]]

    val_dict  = dict(zip(val_rows["userID"].values,  val_rows["itemID"].values))
    test_dict = dict(zip(test_rows["userID"].values, test_rows["itemID"].values))

    train_users = set(train_df["userID"].unique())
    val_dict    = {u: i for u, i in val_dict.items()  if u in train_users}
    test_dict   = {u: i for u, i in test_dict.items() if u in train_users}

    print(f"Train: {len(train_df)}  "
          f"Val users: {len(val_dict)}  Test users: {len(test_dict)}")
    return train_df, val_dict, test_dict


# ================================================================
# 3. ADJACENCY MATRICES
# ================================================================
def _normalize_adj_m(indices, n_rows, n_cols):
    adj     = torch.sparse_coo_tensor(
        indices, torch.ones(indices.shape[1], device=indices.device),
        torch.Size((n_rows, n_cols))
    )
    row_sum = 1e-7 + torch.sparse.sum(adj,     -1).to_dense()
    col_sum = 1e-7 + torch.sparse.sum(adj.t(), -1).to_dense()
    r_inv   = torch.pow(row_sum, -0.5)[indices[0]]
    c_inv   = torch.pow(col_sum, -0.5)[indices[1]]
    return r_inv * c_inv


def get_norm_adj_mat(interaction_matrix, n_users, n_items):
    n_nodes   = n_users + n_items
    inter_M   = interaction_matrix.tocoo()
    inter_M_t = interaction_matrix.T.tocoo()

    rows = np.concatenate([inter_M.row,           inter_M_t.row + n_users])
    cols = np.concatenate([inter_M.col + n_users, inter_M_t.col          ])
    data = np.ones(len(rows), dtype=np.float32)

    A      = sp.csr_matrix(sp.coo_matrix((data, (rows, cols)),
                                          shape=(n_nodes, n_nodes)))
    sumArr = np.array((A > 0).sum(axis=1)).flatten()
    diag   = np.power(sumArr + 1e-7, -0.5)
    D      = sp.diags(diag)
    L      = sp.coo_matrix(D @ A @ D)

    i    = torch.LongTensor(np.array([L.row, L.col]))
    vals = torch.FloatTensor(L.data)
    return torch.sparse_coo_tensor(
        i, vals, torch.Size((n_nodes, n_nodes))
    ).to(DEVICE)


def get_edge_info(interaction_matrix, n_users, n_items):
    rows   = torch.from_numpy(interaction_matrix.row.astype(np.int64))
    cols   = torch.from_numpy(interaction_matrix.col.astype(np.int64))
    edges  = torch.stack([rows, cols])
    values = _normalize_adj_m(edges, n_users, n_items)
    return edges.to(DEVICE), values.to(DEVICE)


def pre_epoch_processing(edge_indices, edge_values, norm_adj,
                          n_users, n_items, dropout):
    if dropout <= 0.0:
        return norm_adj

    n_nodes    = n_users + n_items
    degree_len = int(edge_values.size(0) * (1.0 - dropout))
    degree_idx = torch.multinomial(edge_values, degree_len)

    keep_indices = edge_indices[:, degree_idx]
    keep_values  = _normalize_adj_m(keep_indices, n_users, n_items)
    all_values   = torch.cat((keep_values, keep_values))

    keep_sym     = keep_indices.clone()
    keep_sym[1] += n_users
    all_indices  = torch.cat((keep_sym, torch.flip(keep_sym, [0])), dim=1)

    return torch.sparse_coo_tensor(
        all_indices, all_values, torch.Size((n_nodes, n_nodes))
    ).to(DEVICE)


# ================================================================
# 4. kNN GRAPH BUILDER
# ================================================================
def get_knn_adj_mat(embeddings, knn_k):
    device       = embeddings.device
    context_norm = embeddings / (
        embeddings.norm(p=2, dim=-1, keepdim=True) + 1e-7)

    chunk = 512
    N     = embeddings.shape[0]
    all_rows, all_cols = [], []
    for start in range(0, N, chunk):
        end       = min(start + chunk, N)
        sim_chunk = context_norm[start:end] @ context_norm.t()
        for local_i in range(end - start):
            sim_chunk[local_i, start + local_i] = -1.0
        _, topk = torch.topk(sim_chunk, knn_k, dim=-1)
        rows    = torch.arange(start, end, device=device).unsqueeze(1).expand(-1, knn_k)
        all_rows.append(rows.flatten())
        all_cols.append(topk.flatten())

    indices = torch.stack([torch.cat(all_rows), torch.cat(all_cols)])
    adj     = torch.sparse_coo_tensor(
        indices, torch.ones(indices.shape[1], device=device),
        torch.Size((N, N))
    )
    row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
    r_inv   = torch.pow(row_sum, -0.5)
    values  = r_inv[indices[0]] * r_inv[indices[1]]
    return torch.sparse_coo_tensor(indices, values, torch.Size((N, N)))


# ================================================================
# 5. ITEM-ITEM (MM) GRAPH  — frozen, cached
# ================================================================
def build_mm_adj(image_feat, text_feat, knn_k, mm_image_weight):
    cache_path = os.path.join(
        BASE, f"mm_adj_lirdrec_{knn_k}_{int(10 * mm_image_weight)}.pt"
    )
    if os.path.exists(cache_path):
        print(f"Loading cached item-item graph  <- {cache_path}")
        return torch.load(cache_path, map_location=DEVICE)

    print("Building frozen item-item (MM) graph...")
    v_feat    = torch.FloatTensor(image_feat).to(DEVICE)
    t_feat    = torch.FloatTensor(text_feat).to(DEVICE)
    image_adj = get_knn_adj_mat(v_feat, knn_k)
    text_adj  = get_knn_adj_mat(t_feat, knn_k)
    mm_adj    = mm_image_weight * image_adj + (1.0 - mm_image_weight) * text_adj

    torch.save(mm_adj, cache_path)
    print(f"Cached  -> {cache_path}")
    return mm_adj.to(DEVICE)


# ================================================================
# 6. USER-USER (PROFILE) GRAPH  — frozen, cached
# ================================================================
def build_uu_adj(profile_feat, knn_k):
    cache_path = os.path.join(BASE, f"uu_adj_profile_{knn_k}.pt")
    if os.path.exists(cache_path):
        print(f"Loading cached user-user graph  <- {cache_path}")
        return torch.load(cache_path, map_location=DEVICE)

    print("Building frozen user-user (profile) graph...")
    p_feat = torch.FloatTensor(profile_feat).to(DEVICE)
    uu_adj = get_knn_adj_mat(p_feat, knn_k)

    torch.save(uu_adj, cache_path)
    print(f"Cached  -> {cache_path}")
    return uu_adj.to(DEVICE)


# ================================================================
# 7. PWC HELPERS
# ================================================================
def update_weights(w1, w2, epoch, base=0.9):
    decay_factor = math.pow(base, epoch)
    w1_updated   = w1 * decay_factor
    weight_sum   = w1_updated + w2
    return w1_updated / weight_sum, w2 / weight_sum


class WeCopy(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.fc2(F.leaky_relu(self.fc1(x)))


# ================================================================
# 8. PWCPlus  — 4-channel adaptive fusion (unchanged)
# ================================================================
class PWCPlus(nn.Module):
    def __init__(self, n_users, input_dim, hidden_dim, device, base, w1):
        super().__init__()
        self.weco_a = WeCopy(input_dim, hidden_dim)
        self.weco_b = WeCopy(input_dim, hidden_dim)
        self.weco_c = WeCopy(input_dim, hidden_dim)
        self.weco_d = WeCopy(input_dim, hidden_dim)

        self.theta = nn.Parameter(
            nn.init.xavier_normal_(
                torch.tensor(
                    np.random.randn(n_users, 4),
                    dtype=torch.float32, requires_grad=True
                ).to(device)
            )
        )
        self.w1, self.w2 = w1, 1 - w1
        self.base        = base
        self.last_att    = self.theta.data

    def update_w(self, epoch):
        self.w1, self.w2 = update_weights(self.w1, self.w2, epoch, self.base)
        self.theta.data  = self.last_att

    def forward(self, a, b, c, p):
        f_att = torch.cat((
            self.weco_a(a),
            self.weco_b(b),
            self.weco_c(c),
            self.weco_d(p),
        ), dim=1)                                         # (M, 4)

        _att = F.softmax(self.w1 * f_att + self.w2 * self.theta, dim=1)
        self.last_att = _att.detach()

        _att = _att.unsqueeze(1)                          # (M, 1, 4)
        return torch.cat((
            _att[:, :, 0] * a,
            _att[:, :, 1] * b,
            _att[:, :, 2] * c,
            _att[:, :, 3] * p,
        ), dim=1)                                         # (M, 4d)


# ================================================================
# 9. CROSS-ATTENTION SCORER
#
#  Core idea:
#    The user's 768-d profile acts as a QUERY over the three item
#    modalities (visual, text, spectral). For each (user, item) pair,
#    the scorer computes how much of each modality to trust for
#    THIS user, then scores the item on that user-specific mixture.
#
#  A user whose profile says "organic wood toys, sensory development"
#  will naturally attend more to visual features.
#  A user whose profile says "CPSC certified, BPA-free, pediatrician
#  recommended" will attend more to text features.
#  The model learns this automatically — no manual feature selection.
#
#  Mechanism:
#    query_u    = W_q(profile_u)                            (d,)
#    M_i        = stack([v_i, t_i, s_i])                   (3, d)
#    attn_w_ui  = softmax(query_u · M_i.T / √d)            (3,)
#    attended_i = attn_w_ui @ M_i                           (d,)
#    ca_score   = query_u · attended_i                      scalar
#
#  This is a bilinear form: ca_score = q^T * softmax(q^T M / √d) * M
#  It is NOT decomposable into u_rep · i_rep, which is what makes
#  it different from every existing recommendation model.
#
#  Training:   evaluated on batch (u, pos, neg) triplets efficiently
#  Inference:  evaluated in user batches over all N items
#
#  The final ranking score blends CF and CA:
#    score(u,i) = cf_score(u,i) + alpha * ca_score(u,i)
#  where alpha is a learned scalar (initialised to CA_ALPHA_INIT).
# ================================================================
class CrossAttentionScorer(nn.Module):
    def __init__(self, profile_dim, embed_dim):
        """
        profile_dim : 768
        embed_dim   : EMBEDDING_DIM (64) — query and modality dimension
        """
        super().__init__()
        self.scale = math.sqrt(embed_dim)

        # Profile → query vector in the same space as item modalities
        self.query_proj = nn.Sequential(
            nn.Linear(profile_dim, 256),
            nn.GELU(),
            nn.Linear(256, embed_dim)
        )

        # Learned blend weight: how much CA score contributes to final ranking
        # Initialised conservatively — grows if CA signal is useful
        self.alpha = nn.Parameter(torch.tensor(CA_ALPHA_INIT))

    # ------------------------------------------------------------------
    def _attend(self, queries, item_mods):
        """
        Per-pair attention.
        queries   : (..., d)
        item_mods : (..., 3, d)   — same leading dims as queries
        Returns   : (...,) scores
        """
        # attn_logits: (..., 3)
        attn_logits = torch.einsum('...d,...kd->...k', queries, item_mods) / self.scale
        attn_w      = F.softmax(attn_logits, dim=-1)           # (..., 3)
        # attended item rep: weighted sum of modalities
        attended    = torch.einsum('...k,...kd->...d', attn_w, item_mods)  # (..., d)
        # score: query · attended
        return (queries * attended).sum(-1)                    # (...,)

    # ------------------------------------------------------------------
    def score_pos(self, queries, pos_item_mods):
        """
        queries       : (B, d)
        pos_item_mods : (B, 3, d)
        Returns       : (B,)
        """
        return self._attend(queries, pos_item_mods)

    # ------------------------------------------------------------------
    def score_neg(self, queries, neg_item_mods):
        """
        queries       : (B, d)
        neg_item_mods : (B, N_NEG, 3, d)
        Returns       : (B, N_NEG)
        """
        q_exp = queries.unsqueeze(1).expand_as(
            neg_item_mods[:, :, 0, :])                         # (B, N_NEG, d)
        return self._attend(q_exp, neg_item_mods)

    # ------------------------------------------------------------------
    def score_all(self, queries, item_mod_stack, batch_size=CA_INFER_BATCH):
        """
        All-pairs cross-attention scoring for full-ranking inference.
        Batches over users to avoid OOM.

        queries        : (M, d)
        item_mod_stack : (N, 3, d)
        Returns        : (M, N)
        """
        M = queries.size(0)
        N = item_mod_stack.size(0)
        out = torch.zeros(M, N, device=queries.device)

        for start in range(0, M, batch_size):
            end     = min(start + batch_size, M)
            q_batch = queries[start:end]                       # (bs, d)
            bs      = q_batch.size(0)

            # (bs, N, 3) attention logits
            attn_logits = torch.einsum(
                'bd,nkd->bnk', q_batch, item_mod_stack) / self.scale
            attn_w = F.softmax(attn_logits, dim=-1)           # (bs, N, 3)

            # (bs, N, d) attended item reps
            attended = torch.einsum('bnk,nkd->bnd', attn_w, item_mod_stack)

            # (bs, N) scores
            out[start:end] = torch.einsum('bd,bnd->bn', q_batch, attended)

        return out


# ================================================================
# 10. MODEL  — LIRDRec + Profile Cross-Attention
#
#  Two complementary scoring paths:
#
#  CF path (LightGCN):
#    4-channel bipartite GCN propagates user preferences and item
#    features through the interaction graph. PWCPlus fuses the
#    4 channels with per-user learned attention. Produces
#    user_rep (M, 4d) and item_rep (N, 4d).
#    Score_cf = dot(user_rep, item_rep)
#
#  Cross-Attention path:
#    Profile (768d) → query (64d) attends over 3 item modalities
#    (visual, text, spectral — each 64d) for every (user, item) pair.
#    The attention weights tell the model which modality matters for
#    each user. Score_ca is a bilinear profile×modality score.
#    Score_ca = query · softmax(query · [v,t,s].T / √d) @ [v,t,s]
#
#  Final score:
#    score(u, i) = Score_cf + alpha * Score_ca
#    where alpha is a learned scalar, starting at CA_ALPHA_INIT.
# ================================================================
class LIRDRecCrossAttn(nn.Module):
    def __init__(self, n_users, n_items,
                 image_feat, text_feat, profile_feat,
                 norm_adj, mm_adj, uu_adj):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.mm_adj  = mm_adj
        self.uu_adj  = uu_adj

        v_dim = image_feat.shape[1]
        t_dim = text_feat.shape[1]
        p_dim = profile_feat.shape[1]   # 768

        # ── item modality embeddings (trainable) ──
        self.image_embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(image_feat), freeze=False)
        self.text_embedding  = nn.Embedding.from_pretrained(
            torch.FloatTensor(text_feat),  freeze=False)

        # ── profile embedding (frozen — uu_adj built from raw features) ──
        self.profile_embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(profile_feat), freeze=True)
        # Used for GCN profile channel
        self.profile_trs = nn.Linear(p_dim, EMBEDDING_DIM)   # 768 → 64

        # ── item feature MLPs ──
        self.v_MLP   = nn.Linear(v_dim,             4 * EMBEDDING_DIM)
        self.v_MLP_1 = nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM, bias=False)
        self.t_MLP   = nn.Linear(t_dim,             4 * EMBEDDING_DIM)
        self.t_MLP_1 = nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM, bias=False)
        self.s_MLP   = nn.Linear(v_dim + t_dim,     4 * EMBEDDING_DIM)
        self.s_MLP_1 = nn.Linear(4 * EMBEDDING_DIM, EMBEDDING_DIM, bias=False)

        # DCT-interleaved spectral features — frozen buffer
        w_v = dct.dct(torch.FloatTensor(image_feat), norm='ortho')
        w_t = dct.dct(torch.FloatTensor(text_feat),  norm='ortho')
        self.register_buffer("interleaved_feat", torch.cat([w_v, w_t], dim=1))

        # ── profile warm-start for p_preference ──
        profile_t  = torch.FloatTensor(profile_feat).to(DEVICE)
        _init_proj = nn.Linear(p_dim, EMBEDDING_DIM, bias=False).to(DEVICE)
        nn.init.xavier_uniform_(_init_proj.weight)

        with torch.no_grad():
            p_proj        = F.normalize(_init_proj(profile_t), dim=1)
            p_proj_smooth = torch.sparse.mm(uu_adj, p_proj)
            p_proj_smooth = F.normalize(p_proj_smooth, dim=1)

        # ── per-user preference parameters ──
        self.v_preference  = nn.Parameter(
            nn.init.xavier_normal_(torch.zeros(n_users, EMBEDDING_DIM)))
        self.t_preference  = nn.Parameter(
            nn.init.xavier_normal_(torch.zeros(n_users, EMBEDDING_DIM)))
        self.id_preference = nn.Parameter(
            nn.init.xavier_normal_(torch.zeros(n_users, EMBEDDING_DIM)))
        self.p_preference  = nn.Parameter(p_proj_smooth.clone())

        # ── PWCPlus: 4-channel adaptive fusion for CF path ──
        self.fusion_module = PWCPlus(
            n_users, EMBEDDING_DIM, EMBEDDING_DIM // 4,
            DEVICE, DECAY_BASE, DECAY_WEIGHT
        )

        # ── CrossAttentionScorer: profile-conditioned modality attention ──
        self.ca_scorer = CrossAttentionScorer(p_dim, EMBEDDING_DIM)

    # ------------------------------------------------------------------
    def _item_modality_reps(self):
        """
        Compute and return all three item modality representations.
        Called once per forward pass; results shared between CF and CA paths.
        Returns:
            tmp_v : (N, d)  visual rep
            tmp_t : (N, d)  text rep
            tmp_s : (N, d)  spectral rep
            mod_stack : (N, 3, d)  stacked for cross-attention
        """
        tmp_v = self.v_MLP_1(F.leaky_relu(self.v_MLP(
            self.image_embedding.weight)))                     # (N, d)
        tmp_t = self.t_MLP_1(F.leaky_relu(self.t_MLP(
            self.text_embedding.weight)))                      # (N, d)
        tmp_s = self.s_MLP_1(F.leaky_relu(self.s_MLP(
            self.interleaved_feat)))                           # (N, d)

        # Stack modalities for cross-attention: (N, 3, d)
        mod_stack = torch.stack([tmp_v, tmp_t, tmp_s], dim=1)

        return tmp_v, tmp_t, tmp_s, mod_stack

    # ------------------------------------------------------------------
    def forward(self, adj):
        """
        Returns:
            user_rep      : (M, 4d)  — CF user embedding
            item_rep      : (N, 4d)  — CF item embedding
            profile_query : (M, d)   — CA query from profile
            mod_stack     : (N, 3, d)— item modality stack for CA
        """
        tmp_v, tmp_t, tmp_s, mod_stack = self._item_modality_reps()

        # ── profile projection + uu_adj smoothing ──
        p_raw    = self.profile_trs(self.profile_embedding.weight)  # (M, d)
        p_smooth = torch.sparse.mm(self.uu_adj, p_raw)              # (M, d)

        # ── 4-channel GCN input ──
        p_user = self.p_preference + p_smooth
        rep_uv = torch.cat([self.v_preference,  tmp_v], dim=0)      # (M+N, d)
        rep_ut = torch.cat([self.t_preference,  tmp_t], dim=0)
        rep_sh = torch.cat([self.id_preference, tmp_s], dim=0)
        rep_up = torch.cat([
            p_user,
            torch.zeros(self.n_items, EMBEDDING_DIM, device=DEVICE)
        ], dim=0)

        # ── LightGCN — 2 layers, layer-sum ──
        v_x = torch.cat((
            F.normalize(rep_uv),
            F.normalize(rep_ut),
            F.normalize(rep_sh),
            F.normalize(rep_up),
        ), dim=1)                                                    # (M+N, 4d)

        ego_emb        = v_x
        all_embeddings = [ego_emb]
        for _ in range(2):
            ego_emb = torch.sparse.mm(adj, ego_emb)
            all_embeddings.append(ego_emb)
        representation = torch.stack(all_embeddings, dim=0).sum(dim=0)

        # ── split ──
        item_gcn = representation[self.n_users:]                    # (N, 4d)
        vt_rep   = representation[:self.n_users]                    # (M, 4d)
        v_rep    = vt_rep[:,               :   EMBEDDING_DIM]
        t_rep    = vt_rep[:,   EMBEDDING_DIM: 2*EMBEDDING_DIM]
        s_rep    = vt_rep[:, 2*EMBEDDING_DIM: 3*EMBEDDING_DIM]
        p_rep    = vt_rep[:, 3*EMBEDDING_DIM:               ]

        # ── PWCPlus user fusion ──
        user_rep = self.fusion_module(v_rep, t_rep, s_rep, p_rep)   # (M, 4d)

        # ── item-item mm_adj smoothing ──
        h = item_gcn
        for _ in range(1):
            h = torch.sparse.mm(self.mm_adj, h)
        item_rep = item_gcn + h                                      # (N, 4d)

        # ── cross-attention query from raw profile ──
        raw_profile   = self.profile_embedding.weight               # (M, 768)
        profile_query = self.ca_scorer.query_proj(raw_profile)      # (M, d)

        # Cache for evaluate() — mirrors original result_embed approach.
        # evaluate() reads these directly without re-running forward().
        self.result_embed     = torch.cat((user_rep, item_rep)).detach()
        self.cached_pq        = profile_query.detach()
        self.cached_mod_stack = mod_stack.detach()

        return user_rep, item_rep, profile_query, mod_stack

    # ------------------------------------------------------------------
    def calculate_loss(self, adj, users, pos_items, neg_items, profile_reg_w):
        user_rep, item_rep, profile_query, mod_stack = self.forward(adj)

        u  = user_rep[users]                                         # (B, 4d)
        pi = item_rep[pos_items]                                     # (B, 4d)
        ni = item_rep[neg_items]                                     # (B, N_NEG, 4d)

        # ── CF scores ──
        cf_pos = (u * pi).sum(-1)                                    # (B,)
        cf_neg = torch.bmm(ni, u.unsqueeze(-1)).squeeze(-1)          # (B, N_NEG)

        # ── CA scores ──
        q       = profile_query[users]                               # (B, d)

        # pos: (B, 3, d)
        pos_mods = mod_stack[pos_items]
        ca_pos   = self.ca_scorer.score_pos(q, pos_mods)             # (B,)

        # neg: (B, N_NEG, 3, d)
        neg_mods = mod_stack[neg_items]                              # (B, N_NEG, 3, d)
        ca_neg   = self.ca_scorer.score_neg(q, neg_mods)             # (B, N_NEG)

        # ── combined scores ──
        alpha   = self.ca_scorer.alpha
        pos_scores = cf_pos + alpha * ca_pos                         # (B,)
        neg_scores = cf_neg + alpha * ca_neg                         # (B, N_NEG)

        # BPR — multi-negative
        bpr_loss = -F.logsigmoid(
            pos_scores.unsqueeze(1) - neg_scores
        ).mean()

        # Sampled softmax
        all_scores   = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)
        targets      = torch.zeros(all_scores.size(0), dtype=torch.long,
                                   device=all_scores.device)
        softmax_loss = F.cross_entropy(all_scores, targets)

        # L2 reg
        reg_loss = REG_WEIGHT * (
            (user_rep ** 2).mean() +
            (item_rep  ** 2).mean() +
            0.01 * (self.fusion_module.theta ** 2).mean()
        )

        # Annealed profile anchor reg
        profile_proj = self.profile_trs(
            self.profile_embedding.weight).detach()                  # (M, d)
        profile_reg  = F.mse_loss(
            user_rep[:, :profile_proj.shape[1]], profile_proj)

        return (bpr_loss
                + SOFTMAX_LOSS_WEIGHT * softmax_loss
                + reg_loss
                + profile_reg_w * profile_reg)


# ================================================================
# 11. SAMPLING
#    yaml: use_full_sampling: False  → interaction-based BPR sampling
#    yaml: training_neg_sample_num: 1
#
#  Shuffle all training (user, item) pairs and iterate in batches.
#  1 negative sampled uniformly at random per positive pair.
#  steps per epoch = len(train_interactions) // BATCH_SIZE
# ================================================================
def sample_batch(users_arr, items_arr, n_items, train_user_items, idx):
    u_batch   = users_arr[idx]
    pos_batch = items_arr[idx]

    neg_batch = np.empty(len(idx), dtype=np.int64)
    for i, u in enumerate(u_batch):
        neg = random.randrange(n_items)
        while neg in train_user_items[u]:
            neg = random.randrange(n_items)
        neg_batch[i] = neg

    return (
        torch.LongTensor(u_batch).to(DEVICE),
        torch.LongTensor(pos_batch).to(DEVICE),
        torch.LongTensor(neg_batch).to(DEVICE).unsqueeze(1),  # (B, 1) ← N_NEG=1
    )


# ================================================================
# 12. EVALUATION  — full ranking with combined CF + CA scores
#
#  Uses result_embed / cached_pq / cached_mod_stack set by the last
#  training-batch forward() call — no separate forward() here.
#  This matches the original's result_embed caching approach.
#
#  extra_mask: optional dict {user: item} to additionally mask
#  (used at test time to mask val items from the ranking).
# ================================================================
def evaluate(model, train_user_items, eval_dict, extra_mask=None):
    model.eval()
    with torch.no_grad():
        user_rep = model.result_embed[:model.n_users]                # (M, 4d)
        item_rep = model.result_embed[model.n_users:]                # (N, 4d)

        alpha = model.ca_scorer.alpha.item()

        cf_scores = user_rep.cpu() @ item_rep.cpu().T                # (M, N)

        ca_scores = model.ca_scorer.score_all(
            model.cached_pq, model.cached_mod_stack)                 # (M, N)
        ca_scores = ca_scores.cpu()

        all_scores = cf_scores + alpha * ca_scores                   # (M, N)

    r10, r20, n10, n20 = [], [], [], []

    for user, gt_item in eval_dict.items():
        scores       = all_scores[user].clone()
        seen         = list(train_user_items[user])
        scores[seen] = -1e9
        if extra_mask and user in extra_mask:
            scores[extra_mask[user]] = -1e9

        _, ranked = torch.topk(scores, 20)
        ranked    = ranked.numpy()

        hit10 = int(gt_item in ranked[:10])
        hit20 = int(gt_item in ranked[:20])
        r10.append(hit10)
        r20.append(hit20)

        if hit10:
            rank = int(np.where(ranked[:10] == gt_item)[0][0])
            n10.append(1.0 / np.log2(rank + 2))
        else:
            n10.append(0.0)

        if hit20:
            rank = int(np.where(ranked[:20] == gt_item)[0][0])
            n20.append(1.0 / np.log2(rank + 2))
        else:
            n20.append(0.0)

    return (float(np.mean(r10)),  float(np.mean(r20)),
            float(np.mean(n10)),  float(np.mean(n20)))


# ================================================================
# 13. TRAINING LOOP
# ================================================================
def train():
    # yaml: seed: [999]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    inter, n_users, n_items, image_feat, text_feat, profile_feat = load_data()

    # yaml: inter_splitting_label: 'x_label' — use pre-defined split
    train_df, val_dict, test_dict = x_label_split(inter)

    interaction_matrix = sp.coo_matrix(
        (np.ones(len(train_df)),
         (train_df["userID"].values, train_df["itemID"].values)),
        shape=(n_users, n_items), dtype=np.float32
    )

    norm_adj                  = get_norm_adj_mat(interaction_matrix, n_users, n_items)
    edge_indices, edge_values = get_edge_info(interaction_matrix, n_users, n_items)
    mm_adj                    = build_mm_adj(image_feat, text_feat, KNN_K, MM_IMAGE_WEIGHT)
    uu_adj                    = build_uu_adj(profile_feat, UU_KNN_K)

    train_user_items = defaultdict(set)
    for u, i in zip(train_df["userID"].values, train_df["itemID"].values):
        train_user_items[u].add(i)

    # yaml: use_full_sampling: False → iterate all training pairs
    train_users_arr = train_df["userID"].values.astype(np.int64)
    train_items_arr = train_df["itemID"].values.astype(np.int64)
    steps           = len(train_df) // BATCH_SIZE

    model = LIRDRecCrossAttn(
        n_users, n_items,
        image_feat, text_feat, profile_feat,
        norm_adj, mm_adj, uu_adj
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # yaml: learning_rate_scheduler: [1.0, 50] → multiplier 1.0^n = 1.0
    # LR is fixed at 1e-3 — no scheduler applied.

    best_val_r20  = 0.0
    best_test_r20 = 0.0
    best_epoch    = 0
    patience_cnt  = 0
    cur_epoch     = 0

    print(f"\nLIRDRec + Profile Cross-Attention  [corrected config]")
    print(f"[seed={SEED}  epochs={EPOCHS}  val_every={VAL_EVERY}  "
          f"patience={PATIENCE}  lr={LR}  batch={BATCH_SIZE}  N_NEG={N_NEG}]")
    print(f"steps/epoch={steps}  (interaction-based, n_train={len(train_df)})")
    print(f"CA_ALPHA_INIT={CA_ALPHA_INIT}")
    print(f"Architecture:")
    print(f"  CF — 4-channel LightGCN + PWCPlus (v, t, spectral, profile)")
    print(f"  CA — profile query (768→256→64) attends over item modalities")
    print(f"  Score = CF_dot + alpha * CA_bilinear\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        cur_epoch += 1

        model.fusion_module.update_w(cur_epoch)
        masked_adj = pre_epoch_processing(
            edge_indices, edge_values, norm_adj, n_users, n_items, DROPOUT
        )

        # Annealed profile anchor regularization
        anneal_t      = min(epoch / PROFILE_REG_ANNEAL_EPOCHS, 1.0)
        profile_reg_w = (PROFILE_REG_WEIGHT_INIT * (1 - anneal_t)
                         + PROFILE_REG_WEIGHT_FINAL * anneal_t)

        # Shuffle all training interaction indices — RecBole's interaction-
        # list shuffling with use_full_sampling=False
        perm = np.random.permutation(len(train_df))

        total = 0.0
        for step in tqdm(range(steps), desc=f"Epoch {epoch:3d}", leave=False):
            idx = perm[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
            u, pos, neg = sample_batch(
                train_users_arr, train_items_arr, n_items, train_user_items, idx)
            loss = model.calculate_loss(masked_adj, u, pos, neg, profile_reg_w)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()

        avg_loss  = total / steps
        alpha_val = model.ca_scorer.alpha.item()
        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={avg_loss:.4f}  "
              f"lr={LR:.6f}  alpha={alpha_val:.4f}", end="")

        # yaml: eval_step: 1 → evaluate every epoch
        if epoch % VAL_EVERY == 0:
            # Val:  mask training items only
            # Test: mask training + val items (full known history at test time)
            r10, r20, n10, n20     = evaluate(
                model, train_user_items, val_dict)
            tr10, tr20, tn10, tn20 = evaluate(
                model, train_user_items, test_dict, extra_mask=val_dict)

            gap = tr20 - r20
            print(f"\n  Val   R@10={r10:.4f}  R@20={r20:.4f}  "
                  f"N@10={n10:.4f}  N@20={n20:.4f}")
            print(f"  Test  R@10={tr10:.4f}  R@20={tr20:.4f}  "
                  f"N@10={tn10:.4f}  N@20={tn20:.4f}  "
                  f"[test-val={gap:+.4f}]")

            if r20 > best_val_r20:
                best_val_r20  = r20
                best_test_r20 = tr20
                best_epoch    = epoch
                patience_cnt  = 0
                torch.save(model.state_dict(),
                           f"{BASE}/lirdrec_crossattn_best.pth")
                print(f"  *** new best  val R@20={r20:.4f}  "
                      f"test R@20={tr20:.4f}  alpha={alpha_val:.4f} ***")
            else:
                patience_cnt += 1
                print(f"  patience {patience_cnt}/{PATIENCE}")
                if patience_cnt >= PATIENCE:
                    print(f"\nEarly stop at epoch {epoch}.")
                    break
        else:
            print()

    print(f"\n{'='*55}")
    print(f"Best: epoch {best_epoch}")
    print(f"  Val  R@20 = {best_val_r20:.4f}")
    print(f"  Test R@20 = {best_test_r20:.4f}  (at best-val epoch)")
    print(f"{'='*55}")


if __name__ == "__main__":
    train()
