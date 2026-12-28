"""
Assignment 3: Zero-Knowledge Proofs & Oblivious Transfer in Federated Learning
"""
import hashlib, json, os, random, secrets, time
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Group setup 

_SMALL = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]

def is_prime(n):
    for p in _SMALL:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2; s += 1
    for a in _SMALL[:12]:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True

def gen_group(qbits=256, pbits=1024, seed=2026):
    rng = random.Random(seed)
    while True:
        q = rng.getrandbits(qbits) | (1 << (qbits - 1)) | 1
        if is_prime(q):
            break
    while True:
        k = rng.getrandbits(pbits - qbits) | (1 << (pbits - qbits - 1))
        k -= k % 2
        p = k * q + 1
        if p.bit_length() == pbits and is_prime(p):
            return p, q

def _load_group():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "group_params.json")
    if os.path.exists(path):
        d = json.load(open(path)); return int(d["p"]), int(d["q"])
    p, q = gen_group()
    json.dump({"p": str(p), "q": str(q)}, open(path, "w"))
    return p, q

P, Q = _load_group()

def _expand(tag: bytes, nbytes=160):
    out, i = b"", 0
    while len(out) < nbytes:
        out += hashlib.sha256(tag + i.to_bytes(4, "big")).digest(); i += 1
    return out[:nbytes]

def hash_to_group(tag: bytes):
    c = 0
    while True:
        x = int.from_bytes(_expand(tag + c.to_bytes(4, "big")), "big") % P
        y = pow(x, (P - 1) // Q, P)          # project into order-q subgroup
        if y not in (0, 1):
            return y
        c += 1

G = hash_to_group(b"FL-ZKP-OT generator g")
Hh = hash_to_group(b"FL-ZKP-OT generator h")  # nobody knows log_g(h) (nothing-up-my-sleeve)
GINV = pow(G, -1, P)
ELEM_BYTES, SCALAR_BYTES = (P.bit_length() + 7) // 8, (Q.bit_length() + 7) // 8

def rq():           return secrets.randbelow(Q)
def commit(m, r):   return pow(G, m % Q, P) * pow(Hh, r, P) % P

def H(*parts):
    m = hashlib.sha256()
    for x in parts:
        if isinstance(x, int):
            x = x.to_bytes((x.bit_length() + 7) // 8 or 1, "big")
        elif isinstance(x, str):
            x = x.encode()
        m.update(len(x).to_bytes(4, "big")); m.update(x)
    return int.from_bytes(m.digest(), "big") % Q

# PHASE A - Zero-knowledge norm-bound proof
SCALE = 1000                       # fixed-point quantisation of the update
K = 22                             # bits of the range proof
BMAX = (1 << K) - 1                # prove  sum(u_i^2) <= BMAX
NORM_BOUND = BMAX ** 0.5 / SCALE   # ~2.048  (L2 bound enforced on delta)

def prove_square(u, r, t, C, S):
    """Sigma protocol: knowledge of (u,r,r2) with C=g^u h^r and S=C^u h^r2  (=> S commits to u^2)."""
    r2 = (t - r * u) % Q
    a, b, c = rq(), rq(), rq()
    A = pow(G, a, P) * pow(Hh, b, P) % P
    B = pow(C, a, P) * pow(Hh, c, P) % P
    e = H("sq", C, S, A, B)
    return (A, B, (a + e * u) % Q, (b + e * r) % Q, (c + e * r2) % Q)

def verify_square(C, S, pr):
    A, B, zu, zr, z2 = pr
    e = H("sq", C, S, A, B)
    return (pow(G, zu, P) * pow(Hh, zr, P) % P == A * pow(C, e, P) % P and
            pow(C, zu, P) * pow(Hh, z2, P) % P == B * pow(S, e, P) % P)

def prove_bit(Cb, b, rho, idx):
    """CDS OR-proof that Cb commits to 0 or 1:  Cb = h^rho  OR  Cb/g = h^rho."""
    Y = [Cb, Cb * GINV % P]
    w, e_sim, z_sim = rq(), rq(), rq()
    sim = 1 - b
    T = [0, 0]
    T[sim] = pow(Hh, z_sim, P) * pow(Y[sim], (Q - e_sim) % Q, P) % P
    T[b] = pow(Hh, w, P)
    e = H("bit", idx, Cb, T[0], T[1])
    e_b = (e - e_sim) % Q
    z_b = (w + e_b * rho) % Q
    e0 = e_b if b == 0 else e_sim
    z0, z1 = (z_b, z_sim) if b == 0 else (z_sim, z_b)
    return (T[0], T[1], e0, z0, z1)

def verify_bit(Cb, idx, pr):
    T0, T1, e0, z0, z1 = pr
    e = H("bit", idx, Cb, T0, T1)
    e1 = (e - e0) % Q
    Y0, Y1 = Cb, Cb * GINV % P
    return (pow(Hh, z0, P) == T0 * pow(Y0, e0, P) % P and
            pow(Hh, z1, P) == T1 * pow(Y1, e1, P) % P)

def zkp_prove(u, forge=False):
    """
    u: list of python ints (quantised update).  Returns (proof, randomness r).
    Honest prover raises ValueError when ||u||^2 > BMAX (no valid witness exists).
    forge=True: cheating prover that produces a *well-formed-looking* proof anyway (truncated bits).
    """
    d = len(u)
    r = [rq() for _ in u]; t = [rq() for _ in u]
    C = [commit(ui, ri) for ui, ri in zip(u, r)]
    S = [commit(ui * ui, ti) for ui, ti in zip(u, t)]
    sq = [prove_square(u[i] % Q, r[i], t[i], C[i], S[i]) for i in range(d)]
    x = BMAX - sum(ui * ui for ui in u)
    if x < 0 and not forge:
        raise ValueError("update norm exceeds bound: no valid witness")
    xb = x % (1 << K) if forge else x
    bits = [(xb >> j) & 1 for j in range(K)]
    T = sum(t) % Q
    rho = [rq() for _ in range(K - 1)]
    partial = sum((1 << j) * rho[j] for j in range(K - 1)) % Q
    rho.append(((-T - partial) * pow(1 << (K - 1), -1, Q)) % Q)   # so that prod Cb_j^(2^j) = D
    Cb = [commit(bits[j], rho[j]) for j in range(K)]
    orp = [prove_bit(Cb[j], bits[j], rho[j], j) for j in range(K)]
    return {"C": C, "S": S, "sq": sq, "Cb": Cb, "or": orp}, r

def zkp_verify(proof):
    C, S, sq, Cb, orp = proof["C"], proof["S"], proof["sq"], proof["Cb"], proof["or"]
    if not all(verify_square(C[i], S[i], sq[i]) for i in range(len(C))):
        return False
    Sprod = 1
    for s in S:
        Sprod = Sprod * s % P
    D = pow(G, BMAX, P) * pow(Sprod, -1, P) % P             # commits to BMAX - sum(u^2)
    lhs = 1
    for j, c in enumerate(Cb):
        lhs = lhs * pow(c, 1 << j, P) % P
    if lhs != D:
        return False
    return all(verify_bit(Cb[j], j, orp[j]) for j in range(K))

def proof_size_bytes(d):
    elems = d + d + 2 * d + K + 2 * K
    scalars = 3 * d + 3 * K
    return elems * ELEM_BYTES + scalars * SCALAR_BYTES

def check_aggregate_opening(commit_lists, sum_u, sum_r):
    """Homomorphic check: prod_c C_i^(c) == g^(sum u_i) h^(sum r_i)  - binds the aggregate to the proven commitments."""
    for i in range(len(sum_u)):
        prod = 1
        for Cl in commit_lists:
            prod = prod * Cl[i] % P
        if prod != commit(sum_u[i], sum_r[i]):
            return False
    return True

def quantise(delta):
    return [int(v) for v in np.round(np.asarray(delta) * SCALE).astype(np.int64)]

# PHASE B - 1-out-of-N Oblivious Transfer (Chou-Orlandi style, DDH/CDH, semi-honest)
def _keystream(key: bytes, n: int):
    out, c = b"", 0
    while len(out) < n:
        out += hashlib.sha256(key + c.to_bytes(4, "big")).digest(); c += 1
    return out[:n]

def _xor(a, b): return bytes(x ^ y for x, y in zip(a, b))

class OTSender:
    def __init__(self, items):
        self.items = items
        self.a = rq()
        self.A = pow(G, self.a, P)                       # message 1: sender -> receiver
    def respond(self, B):                                 # message 2: receiver -> sender (B), then ciphertexts
        Ainv = pow(self.A, -1, P)
        cts, cur = [], B
        for i, m in enumerate(self.items):
            k = hashlib.sha256(pow(cur, self.a, P).to_bytes(ELEM_BYTES, "big") + i.to_bytes(2, "big")).digest()
            cts.append(_xor(m, _keystream(k, len(m))))
            cur = cur * Ainv % P                           # B * A^-(i+1)
        return cts

class OTReceiver:
    def __init__(self, A, choice):
        self.A, self.c = A, choice
        self.b = rq()
        self.B = pow(G, self.b, P) * pow(A, choice, P) % P   # hides `choice` perfectly
    def decrypt(self, cts):
        k = hashlib.sha256(pow(self.A, self.b, P).to_bytes(ELEM_BYTES, "big") + self.c.to_bytes(2, "big")).digest()
        return _xor(cts[self.c], _keystream(k, len(cts[self.c])))

def ot_transfer(items, choice):
    """Runs a full OT; returns (chosen item, bytes on the wire, sender_view_B, receiver, sender, ciphertexts)."""
    s = OTSender(items); r = OTReceiver(s.A, choice)
    cts = s.respond(r.B)
    got = r.decrypt(cts)
    wire = 2 * ELEM_BYTES + sum(len(c) for c in cts)
    return got, wire, r.B, r, s, cts

# Federated learning substrate (numpy logistic regression)

CSV_PATH = "C:/Assignment_3/data/data.csv"          

def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
def loss_fn(w, X, y, l2=1e-3):
    p = sigmoid(X @ w); eps = 1e-9
    return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + l2 * w @ w / 2
def local_train(w, X, y, steps=10, lr=0.5, l2=1e-3):
    w = w.copy()
    for _ in range(steps):
        w -= lr * (X.T @ (sigmoid(X @ w) - y) / len(y) + l2 * w)
    return w

def load_federated(n_clients=5, alpha=2.0, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=["id", "diagnosis", "Unnamed: 32"], errors="ignore").values.astype(float)
    y = (df["diagnosis"] == "B").astype(float).values          # B (benign)=1, M (malignant)=0
    idx = rng.permutation(len(y)); cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    X = np.hstack([(X - mu) / sd, np.ones((len(y), 1))])
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    while True:                                           # label-skew (Dirichlet) non-IID split
        parts = [[] for _ in range(n_clients)]
        for cls in (0, 1):
            ci = np.where(ytr == cls)[0]; rng.shuffle(ci)
            pr = rng.dirichlet(alpha * np.ones(n_clients))
            for k, chunk in enumerate(np.split(ci, (np.cumsum(pr)[:-1] * len(ci)).astype(int))):
                parts[k] += chunk.tolist()
        if min(len(p) for p in parts) >= 25:
            break
    return [(Xtr[p], ytr[p]) for p in parts], (Xte, yte)

def evaluate(w, Xte, yte):
    pred = (sigmoid(Xte @ w) >= 0.5).astype(float)
    out = {"accuracy": accuracy_score(yte, pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f})
    return out

# PHASE C - FL loop
OT_ETAS = [0.5, 1.0, 1.5, 2.0]     # N = 4 server-side candidate models  c_k = w_{t-1} + eta_k (w_t - w_{t-1})
ATTACK_CYCLE = ["forge_range", "tamper", "signflip"]

def run_fl(method, attack, data, rounds=20, seed=0, mal_client=4):
    clients, (Xte, yte) = data
    d = clients[0][0].shape[1]
    w, w_prev = np.zeros(d), np.zeros(d)
    st = dict(prove_t=[], verify_t=[], ot_t=[], ot_bytes=[], proof_bytes=proof_size_bytes(d),
              mal_total=0, mal_rejected=0, mal_inbound_passed=0, honest_total=0, honest_rejected=0,
              agg_check_fail=0, acc_curve=[])
    for rnd in range(rounds):
        cands = [w_prev + eta * (w - w_prev) for eta in OT_ETAS]
        accepted = []                                   # (quantised update, r, commitments)
        float_updates = []
        for cid, (Xc, yc) in enumerate(clients):
            is_mal = attack and cid == mal_client
            # ---- model download: public (plain/zkp) or via 1-of-N OT (zkp_ot) ----
            if method == "zkp_ot":
                choice = int(np.argmin([loss_fn(c, Xc, yc) for c in cands]))   # private choice (local-data dependent)
                t0 = time.perf_counter()
                items = [c.astype(np.float64).tobytes() for c in cands]
                got, wire, *_ = ot_transfer(items, choice)
                st["ot_t"].append(time.perf_counter() - t0); st["ot_bytes"].append(wire)
                base = np.frombuffer(got, dtype=np.float64).copy()
                assert np.allclose(base, cands[choice])
            else:
                base = w
            delta = local_train(base, Xc, yc) - base
            kind = ATTACK_CYCLE[rnd % 3] if is_mal else None
            if kind in ("forge_range", "tamper"): delta = -50.0 * delta        # boosted sign-flip model-poisoning update
            if kind == "signflip":                delta = -delta               # in-bound poisoning
            # ---- aggregation ----
            if method == "plain":
                accepted.append(delta); 
                if is_mal: st["mal_total"] += 1 if kind != "signflip" else 0; st["mal_inbound_passed"] += kind == "signflip"
                else: st["honest_total"] += 1
                continue
            if not is_mal:                                                     # honest clients clip to bound
                n = np.linalg.norm(delta)
                if n > 0.99 * NORM_BOUND: delta = delta * (0.99 * NORM_BOUND / n)
            u = quantise(delta)
            t0 = time.perf_counter()
            try:
                proof, r = zkp_prove(u)
            except ValueError:                                                 # cannot honestly prove -> cheat
                proof, r = zkp_prove(u, forge=True)
                if kind == "tamper":
                    pr = proof["sq"][0]; proof["sq"][0] = (pr[0], pr[1], (pr[2] + 1) % Q, pr[3], pr[4])
            st["prove_t"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); ok = zkp_verify(proof); st["verify_t"].append(time.perf_counter() - t0)
            if is_mal and kind != "signflip":
                st["mal_total"] += 1; st["mal_rejected"] += (not ok)
            elif is_mal:
                st["mal_inbound_passed"] += ok
            else:
                st["honest_total"] += 1; st["honest_rejected"] += (not ok)
            if ok: accepted.append((u, r, proof["C"]))
        # ---- secure-aggregation (ideal functionality: server only learns the SUM) ----
        if method == "plain":
            agg = np.mean(accepted, axis=0)
        elif accepted:
            sum_u = [sum(a[0][i] for a in accepted) for i in range(d)]
            sum_r = [sum(a[1][i] for a in accepted) % Q for i in range(d)]
            if not check_aggregate_opening([a[2] for a in accepted], sum_u, sum_r):
                st["agg_check_fail"] += 1; agg = np.zeros(d)
            else:
                agg = np.array(sum_u, dtype=float) / SCALE / len(accepted)
        else:
            agg = np.zeros(d)
        w_prev, w = w, w + agg
        st["acc_curve"].append(accuracy_score(yte, (sigmoid(Xte @ w) >= 0.5).astype(float)))
    return evaluate(w, Xte, yte), st


# Test harnesses

def phase_a_tests(d=31):
    print("\n=== PHASE A: ZKP norm-bound proof (d=%d, bound ||delta||_2 <= %.3f) ===" % (d, NORM_BOUND))
    rng = np.random.default_rng(1)
    def mk(norm):
        v = rng.normal(size=d); return quantise(v / np.linalg.norm(v) * norm)
    rows = []
    for name, norm, mode in [("valid (norm 0.5)", 0.5, "honest"), ("valid (norm 2.0, near bound)", 2.0, "honest"),
                             ("zero update", 0.0, "honest"),
                             ("out-of-bound (norm 10), honest prover", 10, "honest"),
                             ("out-of-bound (norm 10), forged range proof", 10, "forge"),
                             ("out-of-bound (norm 50), forged range proof", 50, "forge"),
                             ("valid proof, one response tampered", 0.5, "tamper"),
                             ("valid proof, bit-commitment swapped", 0.5, "swapbit")]:
        u = mk(norm); t0 = time.perf_counter()
        try:
            proof, _ = zkp_prove(u, forge=(mode == "forge")); tp = time.perf_counter() - t0
        except ValueError:
            rows.append((name, "prover cannot build proof", "-", "-")); continue
        if mode == "tamper":
            a = proof["sq"][3]; proof["sq"][3] = (a[0], a[1], a[2], (a[3] + 1) % Q, a[4])
        if mode == "swapbit":
            proof["Cb"][0], proof["Cb"][1] = proof["Cb"][1], proof["Cb"][0]
        t0 = time.perf_counter(); ok = zkp_verify(proof); tv = time.perf_counter() - t0
        rows.append((name, "ACCEPTED" if ok else "REJECTED", "%.0f ms" % (tp * 1e3), "%.0f ms" % (tv * 1e3)))
    print("%-46s %-27s %-10s %-10s" % ("case", "verifier result", "prove", "verify"))
    for r in rows: print("%-46s %-27s %-10s %-10s" % r)
    print("proof size: %.1f KB per update" % (proof_size_bytes(d) / 1024))
    # zero-knowledge sanity: two proofs of the SAME update share no values (fresh randomness)
    u = mk(0.5); p1, _ = zkp_prove(u); p2, _ = zkp_prove(u)
    print("hiding check: commitments of identical update differ across proofs ->", p1["C"][0] != p2["C"][0])
    # aggregate-opening binding check
    us = [mk(0.5) for _ in range(3)]; pr = [zkp_prove(x) for x in us]
    su = [sum(x[i] for x in us) for i in range(d)]; sr = [sum(p[1][i] for p in pr) % Q for i in range(d)]
    ok = check_aggregate_opening([p[0]["C"] for p in pr], su, sr)
    su[0] += 1
    bad = check_aggregate_opening([p[0]["C"] for p in pr], su, sr)
    print("aggregate opening check: honest sum ->", ok, "| substituted update ->", bad)

def phase_b_tests(N=8, trials=40):
    print("\n=== PHASE B: 1-out-of-%d Oblivious Transfer ===" % N)
    items = [("secret-item-%d-" % i).encode() + os.urandom(16) for i in range(N)]
    # correctness
    ok = all(ot_transfer(items, c)[0] == items[c] for c in range(N))
    print("correctness (every index retrievable):", ok)
    # sender privacy: receiver's key opens ONLY the chosen ciphertext
    leaks = 0
    for c in range(N):
        got, wire, B, rcv, snd, cts = ot_transfer(items, c)
        for i in range(N):
            if i == c: continue
            k = hashlib.sha256(pow(rcv.A, rcv.b, P).to_bytes(ELEM_BYTES, "big") + i.to_bytes(2, "big")).digest()
            if _xor(cts[i], _keystream(k, len(cts[i]))) == items[i]: leaks += 1
    print("sender privacy: unselected items recovered by receiver = %d of %d attempts" % (leaks, N * (N - 1)))
    # receiver privacy: the sender's view (B) is consistent with EVERY choice; and carries no statistical signal
    s = OTSender(items); r = OTReceiver(s.A, 3)
    consistent = all(r.B == pow(G, (r.b + s.a * (3 - i)) % Q, P) * pow(s.A, i, P) % P for i in range(N))
    print("receiver privacy: for every candidate index i there is a b_i with B = g^b_i * A^i ->", consistent)
    parity = {c: np.mean([OTReceiver(s.A, c).B & 1 for _ in range(trials * 5)]) for c in (0, N - 1)}
    print("                  mean parity of B for choice 0 / %d: %.2f / %.2f (sender cannot distinguish; ~0.5)" % ((N - 1,) + tuple(parity.values())))
    t0 = time.perf_counter(); [ot_transfer(items, i % N) for i in range(trials)]
    print("OT cost: %.2f ms / transfer, %d bytes on the wire (N=%d, %d-byte items)" %
          ((time.perf_counter() - t0) / trials * 1e3, ot_transfer(items, 0)[1], N, len(items[0])))


def save_result_graphs(results, output_dir):
    """Create graphs from measured Phase C results (no hard-coded/sample values)."""
    graph_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graph_dir, exist_ok=True)

    scenarios = ["clean", "attack"]
    methods = ["plain", "zkp", "zkp_ot"]
    labels = ["Plain FedAvg", "FedAvg + ZKP", "FedAvg + ZKP + OT"]

    # Graph 1: Accuracy and macro-F1 for clean and attack scenarios.
    for metric, title, filename in [
        ("accuracy", "Accuracy comparison", "accuracy_comparison.png"),
        ("f1_macro", "Macro F1-score comparison", "macro_f1_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(scenarios))
        width = 0.24
        for i, (method, label) in enumerate(zip(methods, labels)):
            vals = [results[(sc, method)][metric] for sc in scenarios]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=label)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_xticks(x, ["Clean scenario", "Attack scenario"])
        ax.set_ylim(0, 1.10)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(graph_dir, filename), dpi=200)
        plt.close(fig)

    # Graph 2: ZKP and OT processing overhead (milliseconds).
    fig, ax = plt.subplots(figsize=(9, 5))
    overhead_methods = ["zkp", "zkp_ot"]
    x = np.arange(len(overhead_methods))
    width = 0.25
    for i, (metric, label) in enumerate([
        ("prove_ms", "Proof generation"),
        ("verify_ms", "Proof verification"),
        ("ot_ms", "Oblivious transfer"),
    ]):
        vals = [
            np.mean([results[(sc, method)][metric] for sc in scenarios])
            for method in overhead_methods
        ]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(x, ["FedAvg + ZKP", "FedAvg + ZKP + OT"])
    ax.set_ylabel("Time (milliseconds)")
    ax.set_title("Cryptographic computation overhead")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "cryptographic_overhead.png"), dpi=200)
    plt.close(fig)

    # Graph 3: Out-of-bound malicious update rejection rate.
    fig, ax = plt.subplots(figsize=(8, 5))
    names, vals = [], []
    for method in methods:
        value = results[("attack", method)]["reject_rate_out_of_bound"]
        if value is not None:
            names.append(dict(plain="Plain FedAvg", zkp="FedAvg + ZKP",
                              zkp_ot="FedAvg + ZKP + OT")[method])
            vals.append(value * 100)
    bars = ax.bar(names, vals)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Rejected malicious updates (%)")
    ax.set_title("Out-of-bound malicious update rejection")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(graph_dir, "malicious_update_rejection.png"), dpi=200)
    plt.close(fig)

    print("\nGraphs saved in:", graph_dir)
    for filename in [
        "accuracy_comparison.png", "macro_f1_comparison.png",
        "cryptographic_overhead.png", "malicious_update_rejection.png"
    ]:
        print("  ", os.path.join(graph_dir, filename))


def phase_c(rounds=20, seeds=(0, 1, 2)):
    print("\n=== PHASE C: federated evaluation (5 clients, %d rounds, %d seeds, client 4 malicious in 'attack') ===" % (rounds, len(seeds)))
    results = {}
    for attack in (False, True):
        for method in ("plain", "zkp", "zkp_ot"):
            agg_m, agg_s = [], []
            for sd in seeds:
                data = load_federated(seed=sd)
                m, s = run_fl(method, attack, data, rounds, sd); agg_m.append(m); agg_s.append(s)
            res = {k: float(np.mean([m[k] for m in agg_m])) for k in agg_m[0]}
            res["prove_ms"] = 1e3 * float(np.mean([x for s in agg_s for x in s["prove_t"]] or [0]))
            res["verify_ms"] = 1e3 * float(np.mean([x for s in agg_s for x in s["verify_t"]] or [0]))
            res["ot_ms"] = 1e3 * float(np.mean([x for s in agg_s for x in s["ot_t"]] or [0]))
            res["ot_bytes"] = float(np.mean([x for s in agg_s for x in s["ot_bytes"]] or [0]))
            mt = sum(s["mal_total"] for s in agg_s); mr = sum(s["mal_rejected"] for s in agg_s)
            ht = sum(s["honest_total"] for s in agg_s); hr = sum(s["honest_rejected"] for s in agg_s)
            res["reject_rate_out_of_bound"] = (mr / mt) if (mt and method != "plain") else (0.0 if mt else None)
            res["false_reject_honest"] = (hr / ht) if ht and method != "plain" else 0.0
            res["inbound_signflip_passed"] = int(sum(s["mal_inbound_passed"] for s in agg_s))
            res["agg_check_fail"] = int(sum(s["agg_check_fail"] for s in agg_s))
            results[("attack" if attack else "clean", method)] = res
    hdr = "%-8s %-8s %-7s %-7s %-7s %-7s %-7s %-7s | %-8s %-8s %-8s %-9s | %-9s %-7s"
    print(hdr % ("scenario", "method", "Acc", "P-mac", "R-mac", "F1-mac", "F1-wtd", "P-wtd", "prove ms", "verif ms", "OT ms", "OT bytes", "malRej", "honFR"))
    for (sc, me), r in results.items():
        rej = "n/a" if r["reject_rate_out_of_bound"] is None else "%.0f%%" % (100 * r["reject_rate_out_of_bound"])
        print(hdr % (sc, me, "%.4f" % r["accuracy"], "%.4f" % r["precision_macro"], "%.4f" % r["recall_macro"],
                     "%.4f" % r["f1_macro"], "%.4f" % r["f1_weighted"], "%.4f" % r["precision_weighted"],
                     "%.0f" % r["prove_ms"], "%.0f" % r["verify_ms"], "%.2f" % r["ot_ms"], "%.0f" % r["ot_bytes"],
                     rej if me != "plain" else "0%", "%.1f%%" % (100 * r["false_reject_honest"])))
    print("In-bound sign-flip updates that passed the ZKP (undetectable by a norm proof): ",
          {k[1]: v["inbound_signflip_passed"] for k, v in results.items() if k[0] == "attack"})
    # Human-readable/manual result summary based only on measured experiment values.
    print("\\n=== MANUAL RESULT SUMMARY (measured values) ===")
    print("{:<9} {:<9} {:>10} {:>10} {:>10}".format(
        "Scenario", "Method", "Accuracy", "Macro-F1", "Reject %"))
    for (sc, me), r in results.items():
        reject = r["reject_rate_out_of_bound"]
        reject_text = "N/A" if reject is None else f"{reject * 100:.1f}%"
        print("{:<9} {:<9} {:>10.4f} {:>10.4f} {:>10}".format(
            sc, me, r["accuracy"], r["f1_macro"], reject_text))

    # Save graphs using the actual Phase C measurements.
    output_dir = os.path.dirname(os.path.abspath(__file__))
    save_result_graphs(results, output_dir)

    # Save experimental results as CSV only (no results.json file).
    flat_results = {"%s/%s" % k: v for k, v in results.items()}
    csv_path = os.path.join(output_dir, "results.csv")
    pd.DataFrame.from_dict(flat_results, orient="index").rename_axis("scenario_method").to_csv(csv_path)
    print(f"\nSaved result file:\n  {csv_path}")
    return results

if __name__ == "__main__":
    from contextlib import redirect_stdout

    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, text):
            for stream in self.streams:
                stream.write(text)
                stream.flush()
        def flush(self):
            for stream in self.streams:
                stream.flush()

    if len(sys.argv) > 1:
        CSV_PATH = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    nseeds = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    output_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(output_dir, "experiment_output.txt")
    with open(report_path, "w", encoding="utf-8") as report:
        with redirect_stdout(Tee(sys.stdout, report)):
            print("Dataset:", os.path.abspath(CSV_PATH))
            print("Rounds:", rounds, "| Seeds:", nseeds)
            phase_a_tests()
            phase_b_tests()
            phase_c(rounds=rounds, seeds=tuple(range(nseeds)))
            print(f"\nFull experiment saved : {report_path}")
