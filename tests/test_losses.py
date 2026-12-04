import pytest
import torch
import torch.nn.functional as F

from yelp_regression.losses import get_loss_fn, mse_loss, smooth_l1_loss


@pytest.mark.parametrize("batch", [1, 7])
def test_mse_matches_reference_and_has_gradient(batch):
    torch.manual_seed(0)
    pred = (torch.rand(batch) * 4 + 1).requires_grad_()
    target = torch.randint(1, 6, (batch,)).float()
    loss = mse_loss(pred, target)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert loss.item() == pytest.approx(F.mse_loss(pred, target).item(), rel=1e-6)
    loss.backward()
    assert pred.grad is not None and torch.all(torch.isfinite(pred.grad))
    assert torch.allclose(pred.grad, 2 * (pred.detach() - target) / batch)


@pytest.mark.parametrize("batch", [1, 9])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_smooth_l1_matches_reference(batch, beta):
    torch.manual_seed(1)
    pred = (torch.rand(batch) * 6).requires_grad_()
    target = torch.randint(1, 6, (batch,)).float()
    loss = smooth_l1_loss(pred, target, beta=beta)
    ref = F.smooth_l1_loss(pred, target, beta=beta)
    assert loss.item() == pytest.approx(ref.item(), rel=1e-6)
    loss.backward()
    assert pred.grad is not None and torch.all(torch.isfinite(pred.grad))


def test_smooth_l1_piecewise_values():
    target = torch.tensor([3.0, 3.0])
    # |e| = 0.5 < beta=1 -> 0.5*0.25 = 0.125 ; |e| = 2 >= 1 -> 2 - 0.5 = 1.5
    assert smooth_l1_loss(torch.tensor([3.5, 5.0]), target).item() == pytest.approx((0.125 + 1.5) / 2)


def test_shape_mismatch_never_broadcasts():
    with pytest.raises(ValueError, match="shape mismatch"):
        mse_loss(torch.zeros(4, 1), torch.zeros(4))
    with pytest.raises(ValueError, match="shape mismatch"):
        smooth_l1_loss(torch.zeros(4), torch.zeros(1))
    with pytest.raises(ValueError, match="1-D"):
        mse_loss(torch.zeros(2, 2), torch.zeros(2, 2))


def test_get_loss_fn():
    p, t = torch.tensor([1.0, 4.0]), torch.tensor([1.0, 2.0])
    assert get_loss_fn("mse")(p, t).item() == pytest.approx(2.0)
    assert get_loss_fn("smooth_l1", 1.0)(p, t).item() == pytest.approx(0.75)
    with pytest.raises(ValueError):
        get_loss_fn("cross_entropy")
    with pytest.raises(ValueError):
        smooth_l1_loss(p, t, beta=0)


def test_bf16_inputs_are_upcast():
    p = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    t = torch.tensor([2.0, 2.0])
    assert mse_loss(p, t).dtype == torch.float32
