"""archs/qwen4_dflash2.py on a tiny random draft: the properties the block drafter must keep."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from maxmlx.mlx_backend.archs import qwen4_dflash2 as D  # noqa: E402

H, HEADS, KV, HD, L, V, TL, G, R, K, B = 64, 4, 2, 16, 2, 100, 2, 16, 8, 4, 8


def _config(vocab=V, window=12, layer_ids=(1, 3)):
    return {
        "architectures": ["DFlash2DraftModel"], "is_causal": True, "layer_types": ["sliding_attention"] * L,
        "hidden_size": H, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD, "rms_norm_eps": 1e-6,
        "rope_theta": 1e7, "sliding_window": window, "num_hidden_layers": L, "vocab_size": vocab,
        "dflash_config": {"block_size": B, "mask_token_id": vocab - 1, "target_layer_ids": list(layer_ids),
                          "conv_kernel_size": 2, "conv_group_size": G, "selector_rank": R, "selector_top_k": K},
    }


CFG = _config()


def _f32(a):
    return np.array(a.astype(mx.float32))


def _weights(r, vocab=V, *, identity_conv=False, zero_successor=False):
    """A draft's tensors from `r(*shape, scale=)`, under the checkpoint's names."""
    dtype = r(1).dtype
    w = {"fc.weight": r(H, TL * H), "hidden_norm.weight": r(H, scale=1), "norm.weight": r(H, scale=1)}
    groups = H // G
    for i in range(L):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = r(H, scale=1)
        w[p + "post_attention_layernorm.weight"] = r(H, scale=1)
        w[p + "self_attn.q_proj.weight"] = r(HEADS * HD, H)
        w[p + "self_attn.k_proj.weight"] = r(KV * HD, H)
        w[p + "self_attn.v_proj.weight"] = r(KV * HD, H)
        w[p + "self_attn.o_proj.weight"] = r(H, HEADS * HD)
        w[p + "self_attn.q_norm.weight"] = r(HD, scale=1)
        w[p + "self_attn.k_norm.weight"] = r(HD, scale=1)
        w[p + "mlp.gate_proj.weight"] = r(3 * H, H)
        w[p + "mlp.up_proj.weight"] = r(3 * H, H)
        w[p + "mlp.down_proj.weight"] = r(H, 3 * H)
        for c in ("attention_conv", "mlp_conv"):
            if identity_conv:
                base = np.zeros((2, 2, H), np.float32)
                base[:, 0] = 1.0
                w[p + c + ".base_kernel"] = mx.array(base).astype(dtype)
                w[p + c + ".kernel_projection.weight"] = mx.zeros((4 * groups, H), dtype)
            else:
                w[p + c + ".base_kernel"] = r(2, 2, H, scale=0.5)
                w[p + c + ".kernel_projection.weight"] = r(4 * groups, H)
    w["candidate_selector.hidden_projection.weight"] = r(R, H, scale=1)
    w["candidate_selector.predecessor_codebook"] = r(vocab, R, scale=1)
    w["candidate_selector.successor_codebook"] = mx.zeros((vocab, R), dtype) if zero_successor else r(vocab, R, scale=1)
    return w


class Fixture:
    def __init__(self, *, identity_conv=False, zero_successor=False, seed=0):
        rng = np.random.default_rng(seed)

        def r(*shape, scale=0.05):
            return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)

        self.r = r
        w = _weights(r, identity_conv=identity_conv, zero_successor=zero_successor)
        table, head_w = r(V, H, scale=1), r(V, H, scale=1)
        self.head = lambda x: x @ head_w.T
        self.drafter = D.DFlash2Drafter(w, CFG, embed=lambda ids: table[ids], head=self.head)
        self.features = r(20, TL * H, scale=1)


def test_context_is_the_same_in_one_piece_or_in_pieces_and_keeps_the_window():
    f = Fixture()
    d = f.drafter
    d.extend(f.features)
    once = [_f32(k) for k in d._k], [_f32(v) for v in d._v]
    d.reset()
    for a, b in ((0, 3), (3, 4), (4, 11), (11, 20)):
        d.extend(f.features[a:b])
    assert d.context == 20
    for i in range(L):
        assert d._k[i].shape == (KV, d.window_left, HD)
        assert np.array_equal(once[0][i], _f32(d._k[i]))
        assert np.array_equal(once[1][i], _f32(d._v[i]))


def test_a_block_row_reads_no_later_row():
    f = Fixture()
    d = f.drafter
    d.extend(f.features)
    before = _f32(d.hidden_states(5))
    d.mask_id = 7  # other tokens in the rows after the anchor
    after = _f32(d.hidden_states(5))
    assert np.array_equal(before[0], after[0])
    assert not np.array_equal(before[1:], after[1:])


def test_a_short_block_gives_the_first_proposals_of_the_whole_block():
    f = Fixture()
    d = f.drafter
    d.extend(f.features)
    whole = d.draft(5)
    assert len(whole) == B - 1
    for count in (1, 3, 6):
        assert d.draft(5, count) == whole[:count]


def test_a_compiled_draft_is_the_draft():
    """One compiled function per block width over the context padded to its
    capacity: the lattice of the ops run one by one, as the context grows past
    a capacity step, slides out of the window and starts again."""
    f = Fixture()
    d = f.drafter
    d.cap_step = 4
    traced = set()
    for step, rows in enumerate((0, 1, 2, 3, 1, 4, 2, 5, 2)):  # 20 rows: the window is 15
        if rows:
            d.extend(f.features[d.context : d.context + rows])
        for count in (2, 3, B - 1):
            d.compile(False)
            want = [_f32(a) for a in d.lattice(5 + step, count + 1)]
            proposals = d.draft(5 + step, count)
            d.compiled = getattr(d, "_kept", {})
            got = [_f32(a) for a in d.lattice(5 + step, count + 1)]
            d._kept = d.compiled
            traced.add(count + 1)
            assert np.array_equal(want[0], got[0]), f"candidates, context {d.context}, {count} proposals"
            for a, b in zip(want[1:], got[1:]):
                assert np.allclose(a, b, rtol=1e-3, atol=1e-3), f"scores, context {d.context}, {count} proposals"
            assert d.draft(5 + step, count) == proposals
    assert d.context == 20 and d._stored() == d.window_left
    assert set(d.compiled) == {(b, False) for b in traced}  # one function per block width, whatever the context
    d.reset(7)
    d.compile(False)
    want = d.draft(9, 3)
    d.compiled = d._kept
    assert d.draft(9, 3) == want


def test_candidates_by_the_kernels_are_the_argpartition_s():
    f = Fixture()
    d = f.drafter
    d.extend(f.features[:9])
    assert d.kernel_top
    cand, unary, scores = (_f32(a) for a in d.lattice(5))
    proposals = d.draft(5)
    d.kernel_top = False
    ref_cand, ref_unary, ref_scores = (_f32(a) for a in d.lattice(5))
    assert d.draft(5) == proposals
    for slot in range(B - 1):
        order, ref_order = np.argsort(cand[slot]), np.argsort(ref_cand[slot])
        assert np.array_equal(cand[slot][order], ref_cand[slot][ref_order])
        assert np.array_equal(unary[slot][order], ref_unary[slot][ref_order])
        assert np.all(np.diff(unary[slot]) <= 0)  # the kernels give them largest first
        if slot:
            before = np.argsort(cand[slot - 1]), np.argsort(ref_cand[slot - 1])
            assert np.allclose(scores[slot][before[0]][:, order], ref_scores[slot][before[1]][:, ref_order], atol=1e-5)


class NarrowFixture:
    """A draft over 640 tokens with a 4-bit vocabulary head; the narrow
    vocabulary is the tokens below 256 and from 576 on."""

    V, LEAD, TAIL = 640, 256, 576

    def __init__(self, seed=0):
        import mlx.nn as nn

        rng = np.random.default_rng(seed)

        def r(*shape, scale=0.05):
            return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(mx.bfloat16)

        lin = nn.Linear(H, self.V, bias=False)
        lin.weight = r(self.V, H, scale=1)
        self.head = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
        table = r(self.V, H, scale=1)
        cfg = _config(vocab=self.V)
        cfg["dflash_config"]["mask_token_id"] = self.TAIL - 1  # outside the narrow vocabulary
        self.drafter = D.DFlash2Drafter(_weights(r, vocab=self.V), cfg, embed=lambda ids: table[ids], head=lambda x: self.head(x))
        self.features = r(20, TL * H, scale=1)


@pytest.mark.parametrize("compiled", [False, True])
def test_a_narrow_draft_proposes_the_best_tokens_of_its_vocabulary(compiled):
    f = NarrowFixture()
    d = f.drafter
    d.extend(f.features[:9])
    whole = [_f32(a) for a in d.lattice(5)]
    assert d.lattice(5, narrow=True)[0].tolist() == whole[0].astype(np.int64).tolist()  # no narrow vocabulary yet
    assert d.narrow_vocabulary(f.head, f.LEAD, f.TAIL) and d.in_narrow(0) and d.in_narrow(f.TAIL) and not d.in_narrow(f.LEAD)
    d.compile(compiled)
    logits = _f32(f.head(d.hidden_states(5)[1:]))
    inside = np.array([t < f.LEAD or t >= f.TAIL for t in range(f.V)])
    cand, unary, _ = (_f32(a) for a in d.lattice(5, narrow=True))
    for slot in range(B - 1):
        want = np.argsort(-np.where(inside, logits[slot], -np.inf), kind="stable")[:K]
        assert np.array_equal(np.sort(logits[slot][cand[slot].astype(np.int64)])[::-1], logits[slot][want])
        assert inside[cand[slot].astype(np.int64)].all()
        assert np.array_equal(unary[slot], logits[slot][cand[slot].astype(np.int64)])
    assert any(t >= f.TAIL for t in cand.astype(np.int64).ravel())  # the last rows take part
    for a, b in zip(whole, d.lattice(5)):  # a draft that is not narrow reads the whole head as before
        assert np.array_equal(a, _f32(b))
    assert all(d.in_narrow(t) for t in d.draft(5, 3, narrow=True))
    if compiled:
        assert set(d.compiled) == {(B, True), (B, False), (4, True)}


def test_a_head_that_cannot_be_taken_apart_stays_whole():
    f = Fixture()
    assert not f.drafter.narrow_vocabulary(f.head, 40, 90)
    assert f.drafter.head_narrow is None and not f.drafter.in_narrow(3)


def test_the_worker_drafts_narrow_only_after_enough_tokens_inside():
    f = NarrowFixture()
    d = f.drafter
    d.narrow_vocabulary(f.head, f.LEAD, f.TAIL)
    w = D.WorkerDrafter(d, D.DraftTap(TL), 2)
    asked = []
    d.propose = lambda anchor, n, spec, sample, narrow=False: asked.append(narrow) or (mx.zeros((n,), dtype=mx.int32), ())
    w._ready = lambda: True
    w.start([3] * 10)
    assert not w._narrow()  # too few tokens yet
    w.start([f.LEAD + 1] + [3] * D.NARROW_AFTER)
    assert w._narrow()
    w.draft_lazy(2, None)
    w.commit(1, [f.LEAD + 7])  # the round ends with a token of another script
    assert not w._narrow()
    for _ in range(D.NARROW_AFTER // 2):
        # A round: one draft holds (the drafter's own token 0), then a new token.
        w.draft_lazy(2, None)
        w.commit(1, [9])
    assert w._narrow()
    w.draft_lazy(2, None)
    assert asked == [True] + [False] * (D.NARROW_AFTER // 2) + [True]


def test_an_accepted_draft_of_another_script_ends_the_narrow_drafts():
    """The tokens the drafter counts are the committed ones: its own accepted
    proposals too, which the loop does not hand back."""
    f = NarrowFixture()
    d = f.drafter
    d.narrow_vocabulary(f.head, f.LEAD, f.TAIL)
    w = D.WorkerDrafter(d, D.DraftTap(TL), 2)
    d.propose = lambda anchor, n, spec, sample, narrow=False: (mx.array([3, f.LEAD + 2, 5][:n], dtype=mx.int32), ())
    w._ready = lambda: True
    w.start([3] * D.NARROW_AFTER)
    assert w._narrow()
    w.draft_lazy(2, None)
    w.commit(1, [7])  # the proposal of the other script did not hold
    assert w._narrow()
    w.draft_lazy(2, None)
    w.commit(2, [7])  # it held
    assert not w._narrow() and w._inside == 1


def test_a_block_of_5_to_8_rows_goes_through_a_projection_in_parts():
    """Up to 4 rows and the many rows of a context go in whole."""
    calls = []
    w = mx.array(np.random.default_rng(3).standard_normal((6, 5)).astype(np.float32))

    def call(x):
        calls.append(x.shape[0])
        return x @ w.T

    run = D._in_parts(call)
    for rows, want in ((1, [1]), (4, [4]), (5, [4, 1]), (7, [4, 3]), (8, [4, 4]), (9, [9]), (40, [40])):
        del calls[:]
        x = mx.array(np.random.default_rng(rows).standard_normal((rows, 5)).astype(np.float32))
        got = run(x)
        assert calls == want and got.shape == (rows, 6)
        assert np.allclose(np.array(got), np.array(x @ w.T), atol=1e-6)


def test_convolution_against_a_direct_loop():
    f = Fixture()
    d = f.drafter
    x, delta, base = f.r(B, H, scale=1), f.r(B, 2, H // G, scale=1), f.r(2, H, scale=1)
    got = _f32(d._conv(x, delta, base))
    xn, dn, bn = _f32(x), _f32(delta), _f32(base)
    want = np.zeros((B, H), np.float32)
    for row in range(B):
        for ch in range(H):
            g = ch // G
            want[row, ch] = (bn[0, ch] + dn[row, 0, g]) * xn[row, ch]
            if row >= 1:
                want[row, ch] += (bn[1, ch] + dn[row, 1, g]) * xn[row - 1, ch]
    # bf16 arithmetic in the module, float32 in the loop.
    assert np.abs(got - want).max() <= 0.01 * np.abs(want).max()


def test_fresh_convolution_and_selector_are_no_ops():
    f = Fixture(identity_conv=True, zero_successor=True)
    d = f.drafter
    d.extend(f.features)
    x = f.r(B, H, scale=1)
    y, _ = d._conv_in(x, d.layers[0]["attn_conv"])
    assert np.array_equal(_f32(x), _f32(y))
    unary = _f32(f.head(d.hidden_states(5)[1:])).argmax(-1).tolist()
    assert d.draft(5) == unary


def test_mask_window():
    f = Fixture()
    d = f.drafter
    d.extend(f.features)
    m = np.array(d._mask(d.context, B))
    assert m.shape == (B, d.window_left + B)
    # sliding_window 12: every row sees itself and the 11 keys before it.
    assert (m == 0).sum(-1).tolist() == [12] * B


def test_tap_collects_rows_in_layer_order():
    tap = D.DraftTap(2)
    for step in range(3):
        tap.begin(7, step, 1)
        tap(mx.full((1, 1, 4), 10 * step + 1.0))
        tap(mx.full((1, 1, 4), 10 * step + 2.0))
    assert [f[:3] for f in tap.forwards] == [(7, 0, 1), (7, 1, 1), (7, 2, 1)]
    rows = np.array(tap.take())
    assert rows.shape == (3, 8)
    assert rows[1].tolist() == [11.0] * 4 + [12.0] * 4
    assert tap.forwards == []
    tap.begin(7, 3, 1)
    tap(mx.zeros((1, 1, 4)))
    with pytest.raises(ValueError):
        tap.take()


def test_an_unread_tap_keeps_only_its_last_rows():
    tap = D.DraftTap(1, keep=10)
    for step in range(40):
        tap.begin(7, 4 * step, 4)
        tap(mx.zeros((1, 4, 2)))
    # The newest forward and at least 10 rows before it; a forward is never cut.
    assert [f[1] for f in tap.forwards] == [144, 148, 152, 156]
    assert tap._held == 16


# -- in maxMLX's speculative loop (worker._generate_spec), on a tiny Qwen4 trunk -----------

pytest.importorskip("mlx_lm")
from types import SimpleNamespace  # noqa: E402

from maxmlx.mlx_backend.worker import MlxScheduler  # noqa: E402
from test_qwen4_moe_arch import _float_model, _ids, _plain_decode  # noqa: E402

GREEDY = SimpleNamespace(is_greedy=True, temperature=0.0, top_k=0, top_p=1.0, ignore_eos=True)


class Served:
    """A float Qwen4 trunk with a float32 draft tapped into it, behind a
    scheduler that has only what `_generate_spec` reads; and the trunk's plain
    greedy text."""

    def __init__(self, seed=31, k=3, window=64):
        self.model = _float_model(seed=seed)
        text = self.model.language_model
        rng = np.random.default_rng(seed)

        def r(*shape, scale=0.05):
            return mx.array(rng.standard_normal(shape).astype(np.float32) * scale)

        vocab = text.args.vocab_size
        self.weights, self.config = _weights(r, vocab), _config(vocab, window, (0, 2))
        self.prompt = [int(t) for t in _ids(seed=17, n=14)[0]]
        self.truth = _plain_decode(self.model, self.prompt, 60)
        self.inner = self.fresh()
        self.tap = D.install_taps(text, self.inner.layer_ids, keep=self.inner.window_left + B)
        self.drafter = D.WorkerDrafter(self.inner, self.tap, k)
        s = self.scheduler = MlxScheduler.__new__(MlxScheduler)
        s._mx, s.model, s.draft, s.offload_state = mx, self.model, self.drafter, None
        s.eos_token_ids, s.prefix_store, s._spec_steps, s._spec_tokens = frozenset(), None, 0, 0

    def fresh(self):
        text = self.model.language_model
        return D.DFlash2Drafter(self.weights, self.config, embed=text.model.embed_tokens, head=text.lm_head)

    def decode(self, n, *, sp=GREEDY, cache=None, start=0, each_token=None):
        cache = self.model.make_cache() if cache is None else cache
        out = []
        for item in self.scheduler._generate_spec(list(self.prompt), sp, cache, start):
            if item is None:
                continue
            out.append(int(item[0]))
            if each_token is not None:
                each_token(len(out))
            if len(out) >= n:
                break
        return out

    def committed(self):
        """The text the drafter was told about: the prompt and every committed token."""
        return (self.prompt + self.truth)[: self.drafter._count]

    def oracle(self, wrong_every=3):
        """Drafts from the plain text; every `wrong_every`-th block has one wrong token."""
        calls = []

        def draft(anchor, count=None, narrow=False):
            at = self.drafter._count
            assert anchor == (self.prompt + self.truth)[at - 1]
            drafts = list((self.prompt + self.truth)[at : at + count])
            if len(calls) % wrong_every == 1:
                slot = (len(calls) // wrong_every) % count
                drafts[slot] = (drafts[slot] + 1) % 400 + 4
            calls.append(count)
            return drafts

        def propose(anchor, count, spec=None, sample=False, narrow=False):
            tokens = mx.array(draft(anchor, count), dtype=mx.int32)
            return tokens, (() if spec is None else (tokens[:, None], mx.ones((count, 1))))

        self.inner.draft, self.inner.propose = draft, propose
        return calls

    def clean_context(self, first=0):
        """The context a drafter gets from one forward over the committed text
        (all but its last token), for the positions from `first` on."""
        text = self.committed()
        cache = self.model.make_cache()
        if first:
            mx.eval(self.model(mx.array(text[:first])[None], cache=cache))
        self.tap.clear()
        mx.eval(self.model(mx.array(text[first:-1])[None], cache=cache))
        ref = self.fresh()
        ref.reset(first)
        ref.extend(self.tap.take())
        return ref


def _same_context(got, want):
    assert got.context == want.context
    for i in range(L):
        assert got._k[i].shape == want._k[i].shape
        assert np.abs(_f32(got._k[i]) - _f32(want._k[i])).max() < 2e-3
        assert np.abs(_f32(got._v[i]) - _f32(want._v[i])).max() < 2e-3


def test_worker_rounds_equal_plain_decode_and_keep_the_context():
    """Right drafts and wrong ones: rounds that commit their window, rounds
    that roll back and carry. The text is the plain text, and the context is
    the one a single forward over the committed text gives."""
    f = Served()
    calls = f.oracle()
    out = f.decode(36)
    assert out == f.truth[:36]
    s = f.scheduler
    assert s._spec_tokens / s._spec_steps > 1.8  # most drafts are accepted
    # The loop asks for a draft before the first round and after every round.
    # Some rounds only carried (no room for a draft) or had room for less.
    assert len(calls) < s._spec_steps + 1 and min(calls) < 3
    assert f.inner.context == f.drafter._count - 1 == len(f.committed()) - 1
    _same_context(f.inner, f.clean_context())


def test_worker_rounds_with_the_draft_s_own_proposals_equal_plain_decode():
    f = Served()
    assert f.decode(24) == f.truth[:24]
    _same_context(f.inner, f.clean_context())


def test_proposals_on_the_device_are_the_walk():
    """`propose` is `draft` without the wait: the same path through the
    lattice, as a device array; for a sampled request it is a point mass."""
    d = Fixture().drafter
    d.extend(Fixture().features)
    spec = SimpleNamespace(temperature=0.8, top_k=20, top_p=0.95)
    for count in (1, 3, B - 1):
        want = d.draft(5, count)
        tokens, q = d.propose(5, count)
        assert q == () and tokens.dtype == mx.int32 and tokens.tolist() == want
        tokens, (ids, probs) = d.propose(5, count, spec)
        assert tokens.tolist() == want and ids.tolist() == [[t] for t in want] and probs.tolist() == [[1.0]] * count


def test_a_sampled_proposal_comes_with_its_density():
    """Every slot draws from the lattice scores after the slot before it; the
    density the acceptance test gets is that distribution."""
    d = Fixture().drafter
    d.extend(Fixture().features)
    cand, _, scores = (np.array(a.astype(mx.float32)) for a in d.lattice(5, 4))
    for top_p in (0.0, 0.7):
        spec = SimpleNamespace(temperature=0.6, top_k=20, top_p=top_p)
        seen = set()
        for seed in range(12):
            mx.random.seed(seed)
            tokens, (ids, probs) = d.propose(5, 3, spec, sample=True)
            tokens, ids, probs = tokens.tolist(), np.array(ids), np.array(probs)
            seen.add(tuple(tokens))
            at = 0
            for slot, token in enumerate(tokens):
                want = np.exp((scores[slot, at] - scores[slot, at].max()) / 0.6)
                want /= want.sum()
                if top_p:
                    order = np.argsort(-want, kind="stable")
                    cut = np.where((np.cumsum(want[order]) - want[order]) < top_p, want[order], 0.0)
                    want = np.zeros_like(want)
                    want[order] = cut / cut.sum()
                assert abs(probs[slot].sum() - 1.0) < 1e-5
                got = dict(zip(ids[slot].tolist(), probs[slot].tolist()))
                for c, w in zip(cand[slot].tolist(), want.tolist()):
                    assert abs(got[c] - w) < 1e-4
                assert got[token] > 0.0
                at = cand[slot].tolist().index(token)
        assert len(seen) > 1  # it draws


SAMPLED = SimpleNamespace(is_greedy=False, temperature=0.8, top_k=20, top_p=0.95, ignore_eos=True)


@pytest.mark.parametrize("sample", [False, True])
def test_a_sampled_request_is_judged_against_the_proposal_s_density(sample):
    """A sampler with a bounded support: the lazy round, one wait a round, and
    rejection sampling against a point mass or the lattice's distribution.
    The drafter follows the sampled text."""
    f = Served()
    f.drafter.sample = sample
    lazy = []
    propose = f.inner.propose
    f.inner.propose = lambda *a: (lazy.append(a[3]), propose(*a))[1]
    out = f.decode(20, sp=SAMPLED)
    assert len(out) == 20 and all(0 <= t < 500 for t in out)
    assert lazy and all(flag is sample for flag in lazy)
    assert f.inner.context == f.drafter._count - 1 >= len(f.prompt) + 19


def test_a_sampler_without_a_bounded_support_runs_by_sample_and_match():
    """No top-k: the loop asks `draft` for host tokens, samples the target's
    rows and keeps the drafts that match."""
    f = Served()
    f.inner.propose = None  # not called
    sp = SimpleNamespace(is_greedy=False, temperature=0.8, top_k=0, top_p=1.0, ignore_eos=True)
    out = f.decode(20, sp=sp)
    assert len(out) == 20 and all(0 <= t < 500 for t in out)
    assert f.inner.context == f.drafter._count - 1 >= len(f.prompt) + 19


def test_a_round_with_no_room_or_no_drafts_gives_an_empty_lazy_draft():
    f = Served()
    f.drafter.start(list(f.prompt))
    lz = f.drafter.draft_lazy(0, None)
    assert lz.n == 0 and lz.q == () and lz.tokens.shape == (0,)
    f.drafter._lost = True
    assert f.drafter.draft_lazy(3, None).n == 0


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _gate_rounds(gate, clock, n, *, draft_ms, plain_ms, tokens):
    """`n` rounds through the gate; a round with drafts takes `draft_ms` and
    commits the next of `tokens` (in turn), one without takes `plain_ms` and
    commits one. Returns which rounds got drafts."""
    got = []
    for _ in range(n):
        drafts = gate.begin()
        clock.now += (draft_ms if drafts else plain_ms) / 1e3
        gate.end(tokens[sum(got) % len(tokens)] if drafts else 1)
        got.append(drafts)
    return got


def test_the_gate_keeps_drafts_that_pay():
    clock = _Clock()
    gate = D.DraftGate(clock=clock)
    got = _gate_rounds(gate, clock, 200, draft_ms=36.0, plain_ms=19.0, tokens=(3,))
    # 12 ms a token against 19: after the probe, the 4 rounds that time a
    # round without drafts are the only ones without.
    assert got[: gate.PROBE] == [True] * gate.PROBE
    assert got.count(False) == gate.CALIBRATE
    assert gate.drafting and gate.plain_ms == pytest.approx(19.0) and gate.draft_ms == pytest.approx(12.0)


def test_the_gate_holds_drafts_that_do_not_pay_and_probes_again():
    clock = _Clock()
    gate = D.DraftGate(clock=clock)
    got = _gate_rounds(gate, clock, 1200, draft_ms=36.0, plain_ms=19.0, tokens=(1, 2))
    # 24 ms a token against 19: probes of 6 rounds between holds of 48, 96, 192, 384, 384 rounds.
    runs, at = [], 0
    while at < len(got):
        end = at
        while end < len(got) and got[end] == got[at]:
            end += 1
        runs.append((got[at], end - at))
        at = end
    assert runs[:2] == [(True, gate.PROBE), (False, gate.CALIBRATE + gate.HOLD)]
    assert [n for drafts, n in runs if drafts] == [gate.PROBE] * sum(1 for d, _ in runs if d)
    holds = [n for drafts, n in runs[2:-1] if not drafts]
    assert holds[:3] == [96, 192, 384] and set(holds[3:]) <= {384}
    assert sum(n for drafts, n in runs if drafts) < 0.04 * len(got)
    # The text changes: drafts pay now, and the next probe finds it.
    got = _gate_rounds(gate, clock, 600, draft_ms=36.0, plain_ms=19.0, tokens=(3,))
    assert all(got[-100:]) and gate.hold == gate.HOLD


def test_the_gate_ignores_one_slow_round_and_can_be_off():
    clock = _Clock()
    gate = D.DraftGate(clock=clock)
    _gate_rounds(gate, clock, gate.PROBE + gate.CALIBRATE, draft_ms=36.0, plain_ms=19.0, tokens=(2, 3))
    assert gate.drafting
    for i in range(gate.RUN):
        assert gate.begin()
        clock.now += (400.0 if i == 5 else 36.0) / 1e3  # a trace, a page fault
        gate.end(2 + i % 2)
    assert gate.drafting
    off = D.DraftGate(on=False, clock=clock)
    assert all(_gate_rounds(off, clock, 100, draft_ms=90.0, plain_ms=19.0, tokens=(1,)))


class _ScriptedGate(D.DraftGate):
    """Drafts in the rounds the script says."""

    def __init__(self, script):
        super().__init__(on=True)
        self.script, self.rounds = script, []

    def reset(self):
        super().reset()
        self.at = 0

    def begin(self):
        drafts = self.script[self.at % len(self.script)] == "d"
        self.at += 1
        self.rounds.append(drafts)
        return drafts

    def end(self, tokens):
        pass


def test_rounds_without_drafts_leave_their_rows_for_the_next_draft():
    """Gated rounds are windows of committed tokens only: the text stays the
    plain text, and the first draft after them has the whole context."""
    f = Served()
    f.drafter.gate = gate = _ScriptedGate("dd-----d--dd---")
    calls = f.oracle(wrong_every=4)
    extends = []
    extend = f.inner.extend
    f.inner.extend = lambda rows: (extends.append(rows.shape[0]), extend(rows))[1]
    out = f.decode(40)
    assert out == f.truth[:40]
    assert gate.rounds.count(False) > 10 and len(calls) == gate.rounds.count(True)
    assert max(extends) >= 5  # the rows of several rounds went in as one piece
    # The context a draft round leaves is the whole committed text's.
    while not gate.rounds[-1]:
        out = f.decode(len(out) + 1)
    assert f.inner.context == f.drafter._count - 1
    _same_context(f.inner, f.clean_context())


def test_a_restored_prefix_starts_the_context_later():
    """The target's cache already holds the first tokens (a prefix-cache hit):
    the draft gets no rows for them."""
    f = Served()
    f.oracle()
    cache, first = f.model.make_cache(), 6
    mx.eval(f.model(mx.array(f.prompt[:first])[None], cache=cache))
    assert f.decode(24, cache=cache, start=first) == f.truth[:24]
    assert f.inner._k[0].shape[1] == f.inner.context - first
    _same_context(f.inner, f.clean_context(first))


def test_a_long_context_keeps_the_window():
    f = Served(window=12)
    f.oracle()
    assert f.decode(30) == f.truth[:30]
    assert f.inner._k[0].shape[1] == f.inner.window_left == 11
    want = f.clean_context()
    assert np.abs(_f32(f.inner._k[1]) - _f32(want._k[1])).max() < 2e-3


def test_another_request_s_forward_is_not_read_and_its_round_stops_the_drafts():
    f = Served()
    f.oracle()
    other = f.model.make_cache()

    def forward_only(n):
        if n in (5, 9):  # e.g. a request that decodes without the drafter
            mx.eval(f.model(mx.array([[7, 8, 9]]), cache=other))

    assert f.decode(20, each_token=forward_only) == f.truth[:20]
    assert not f.drafter._lost
    _same_context(f.inner, f.clean_context())

    def a_round(n):
        if n == 5:  # a second speculative request: draft, window, commit
            f.drafter.draft()
            mx.eval(f.model(mx.array([[7, 8, 9]]), cache=other))
            f.drafter.commit(0, [9])

    assert f.decode(20, each_token=a_round) == f.truth[:20]
    assert f.drafter._lost and f.drafter.draft() == []
    f.drafter.start(f.prompt)  # the next request drafts again
    assert not f.drafter._lost


def test_the_arch_gives_the_worker_its_drafters(tmp_path):
    """`--draft-model <dir>`: a DFlash2 draft directory is this architecture's
    own; any other reference goes back to the worker's loaders."""
    import json

    from maxmlx.mlx_backend.archs import qwen4_moe

    f = Served()
    assert qwen4_moe.load_drafter(f.model, "", "some/other-model", 3) is None
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    assert qwen4_moe.load_drafter(f.model, "", str(tmp_path), 3) is None
    (tmp_path / "config.json").write_text(json.dumps(f.config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), f.weights)
    drafter = qwen4_moe.load_drafter(f.model, "", str(tmp_path), 3)
    assert isinstance(drafter, D.WorkerDrafter) and drafter.k == 3
    text = f.model.language_model
    assert text.model.draft_tap is drafter.tap and text.model.layers[1].draft_tap is drafter.tap
    f.scheduler.draft = f.drafter = drafter
    f.inner, f.tap = drafter.inner, drafter.tap
    assert f.decode(16) == f.truth[:16]
