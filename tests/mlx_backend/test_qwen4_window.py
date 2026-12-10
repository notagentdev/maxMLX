"""The Qwen4 wide-window projections (archs/qwen4_window.py): 5 to 8 rows through the small-M kernel."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from maxmlx.mlx_backend import verify_qmm  # noqa: E402
from maxmlx.mlx_backend.archs import qwen4_window  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _linear(inputs=256, outputs=64, bits=4, seed=0):
    mx.random.seed(seed)
    lin = nn.Linear(inputs, outputs, bias=False).to_quantized(group_size=64, bits=bits)
    lin.set_dtype(mx.bfloat16)  # scales and biases as a served pack has them
    return lin


@pytest.fixture
def patch():
    """The process-wide small-M patch, as a served model has it."""
    was = bool(verify_qmm._PATCHED)
    verify_qmm.install()
    qwen4_window.max_rows.cache_clear()
    yield verify_qmm._PATCHED["stats"]
    if not was:
        verify_qmm.uninstall()
    qwen4_window.max_rows.cache_clear()


def _rows(rows, inputs=256, seed=1):
    mx.random.seed(seed)
    return mx.random.normal((1, rows, inputs)).astype(mx.bfloat16)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = _linear()
        self.inner = [_linear(seed=2), nn.Linear(8, 8)]


def test_widen_changes_the_plain_quantized_projections_once():
    net = _Net()
    assert qwen4_window.widen(net) == 2
    assert type(net.a) is qwen4_window.WindowLinear and type(net.inner[0]) is qwen4_window.WindowLinear
    assert type(net.inner[1]) is nn.Linear
    assert qwen4_window.widen(net) == 0


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("rows", [5, 6, 7, 8])
def test_a_wide_window_takes_the_kernel_and_gives_the_stock_values(patch, rows, bits):
    lin = _linear(bits=bits)
    x = _rows(rows)
    stock = verify_qmm._PATCHED["original"](lin, x)
    lin.__class__ = qwen4_window.WindowLinear
    before = dict(patch)
    out = lin(x)
    assert dict(patch) == before  # neither the patch's kernel nor its stock path: the class's own call
    assert out.shape == stock.shape and out.dtype == stock.dtype
    assert mx.allclose(out.astype(mx.float32), stock.astype(mx.float32), rtol=2e-2, atol=2e-2).item()


@pytest.mark.parametrize("rows", [5, 8])
def test_a_wide_window_row_is_the_row_of_a_narrow_window(patch, rows):
    """A row does not depend on the rows beside it: the kernel gives it the bits it has in a window of 2."""
    lin = _linear()
    x = _rows(rows)
    lin.__class__ = qwen4_window.WindowLinear
    wide = lin(x)
    for i in range(rows - 1):
        narrow = lin(x[:, i : i + 2])
        assert mx.array_equal(wide[:, i], narrow[:, 0]).item(), i
    assert mx.array_equal(wide[:, rows - 1], lin(x[:, rows - 2 :])[:, 1]).item()


@pytest.mark.parametrize("rows", [1, 2, 4, 9, 40])
def test_other_rows_stay_with_the_base_class(patch, rows):
    lin = _linear()
    x = _rows(rows)
    base = lin(x)
    lin.__class__ = qwen4_window.WindowLinear
    assert mx.array_equal(lin(x), base).item()


def test_the_switch_and_a_missing_patch_keep_the_stock_path(patch, monkeypatch):
    lin = _linear()
    x = _rows(6)
    stock = verify_qmm._PATCHED["original"](lin, x)
    lin.__class__ = qwen4_window.WindowLinear
    monkeypatch.setenv("MAXMLX_QWEN4_WINDOW_ROWS", "4")
    qwen4_window.max_rows.cache_clear()
    assert mx.array_equal(lin(x), stock).item()
    monkeypatch.delenv("MAXMLX_QWEN4_WINDOW_ROWS")
    qwen4_window.max_rows.cache_clear()
    monkeypatch.setattr(verify_qmm, "_PATCHED", {})
    assert mx.array_equal(lin(x), stock).item()


def test_a_shape_the_kernel_does_not_take_stays_on_the_stock_path(patch):
    lin = _linear(outputs=48)  # 48 outputs: not whole threadgroups of 32 columns
    x = _rows(6)
    stock = verify_qmm._PATCHED["original"](lin, x)
    lin.__class__ = qwen4_window.WindowLinear
    assert mx.array_equal(lin(x), stock).item()
