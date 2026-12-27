"""Numerical checks for the public PyTorch/Triton mixer."""

from copy import deepcopy

import pytest


@pytest.fixture
def sample():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("SPARC GPU tests require a CUDA device")
    pytest.importorskip("triton")
    from sparc_gpu import SPARCMixer

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(1729)
        # Exercise masked lanes, two complete chunks and nonzero controls.
        x = torch.randn(2, 32, 48)
        mixer = SPARCMixer(x.size(-1))
        mixer.phase_direction.normal_(std=0.05)
        mixer.radial_direction.normal_(std=0.05)
        mixer.write_phase_response.normal_(std=0.2)
        mixer.write_radial_response.normal_(std=0.2)
        return torch, mixer, x, torch.randn_like(x)


@pytest.mark.parametrize("backend", ["auto", "chunk16", "shared_sfu_chunk16"])
def test_training_matches_eager(sample, backend):
    torch, reference, x, upstream = sample
    mixer = deepcopy(reference).cuda()
    mixer.set_scan_backend(backend)
    if backend == "shared_sfu_chunk16":
        mixer.set_controller_projection_dtype("fp32_cache_save")
    # The CPU path also evaluates the writes with ordinary PyTorch autograd.
    reference.set_scan_backend("framework_eager")
    x_cuda = x.cuda().requires_grad_()
    expected, _ = reference(x.requires_grad_())
    actual, cache = mixer(x_cuda)
    assert cache is None
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=1e-5)

    expected.backward(upstream)
    actual.backward(upstream.cuda())
    for name, param in {"input": x_cuda, **dict(mixer.named_parameters())}.items():
        target = x if name == "input" else reference.get_parameter(name)
        assert param.grad is not None and target.grad is not None, name
        torch.testing.assert_close(
            param.grad.cpu(),
            target.grad,
            rtol=3e-4,
            atol=2e-4,
            msg=lambda message, name=name: f"{name} gradient: {message}",
        )


@pytest.mark.parametrize("prepared", [False, True])
def test_cached_steps_match_sequence(sample, prepared):
    torch, mixer, x, _ = sample
    mixer = mixer.cuda().eval()
    x = x.cuda()
    with torch.no_grad():
        expected, final_state = mixer(x, return_cache=True)
        prefix, state = mixer(x[:, :-5], return_cache=True)
        if prepared:
            mixer.prepare_inference()
        outputs = [prefix]
        for token in x[:, -5:].unbind(dim=1):
            output, state = mixer.step(token, state, segment_pos=None)
            outputs.append(output.unsqueeze(1))

    torch.testing.assert_close(
        torch.cat(outputs, dim=1), expected, rtol=2e-5, atol=1e-5
    )
    assert len(state) == 2
    for part in state:
        assert part.shape == (x.size(0), x.size(-1) // 2)
        assert part.dtype == torch.float32
    torch.testing.assert_close(state, final_state, rtol=2e-5, atol=1e-5)


def test_training_with_cache(sample):
    torch, reference, x, upstream = sample
    mixer = deepcopy(reference).cuda()
    reference.set_scan_backend("framework_eager")
    x_cuda = x.cuda().requires_grad_()
    expected, ref_cache = reference(x.requires_grad_(), return_cache=True)
    actual, cache = mixer(x_cuda, return_cache=True)
    torch.testing.assert_close(
        tuple(a.cpu() for a in cache), ref_cache, rtol=2e-5, atol=1e-5
    )
    (expected.mul(upstream).sum() + ref_cache[0].sum()).backward()
    (actual.mul(upstream.cuda()).sum() + cache[0].sum()).backward()
    torch.testing.assert_close(x_cuda.grad.cpu(), x.grad, rtol=3e-4, atol=2e-4)


def test_cache_validation_and_reset(sample):
    torch, mixer, x, _ = sample
    mixer = mixer.cuda().eval()
    x = x.cuda()
    with torch.no_grad():
        _, state = mixer(x[:, :-1], return_cache=True)
        mixer.prepare_inference()
        token = x[:, -1]
        with pytest.raises(ValueError, match="shape"):
            mixer.step(token, (state[0][:, :-1], state[1]))
        with pytest.raises(ValueError, match="FP32"):
            mixer.step(token, (state[0].half(), state[1]))
        with pytest.raises(ValueError, match="width"):
            mixer(token)
        strided = tuple(part.T.contiguous().T for part in state)
        actual, _ = mixer.step(token, strided, torch.tensor([0, 31], device="cuda"))
        first, _ = mixer(x[:1, -1:])
        second, _ = mixer(x[1:])
        expected = torch.cat([first[:, -1], second[:, -1]], 0)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)


def test_bfloat16_shared_scan(sample):
    torch, mixer, x, _ = sample
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    mixer = mixer.cuda()
    x = x.repeat(2, 2, 1).cuda().bfloat16().requires_grad_()
    output, _ = mixer(x)
    output.float().square().mean().backward()
    for tensor in (x, *mixer.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    with torch.no_grad():
        full, final = mixer(x, return_cache=True)
        _, cache = mixer(x[:, :-1], return_cache=True)
        mixer.prepare_inference()
        predicted, step_state = mixer.step(x[:, -1], cache)
    torch.testing.assert_close(output.float(), full.float(), rtol=0.02, atol=0.01)
    torch.testing.assert_close(
        predicted.float(), full[:, -1].float(), rtol=0.02, atol=0.01
    )
    torch.testing.assert_close(step_state, final, rtol=0.01, atol=0.005)
