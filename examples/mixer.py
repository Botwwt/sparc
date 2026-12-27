"""Train on a short sequence, then decode one more position using the cache."""

import torch

from sparc_gpu import SPARCMixer


def main():
    torch.manual_seed(0)
    model = SPARCMixer(width=128).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 64, 128, device="cuda")
    output, _ = model(x)
    loss = output.square().mean()
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        _, cache = model(x, return_cache=True)
        token = torch.randn(2, 128, device="cuda")
        model.prepare_inference()
        y, cache = model.step(token, cache, segment_pos=None)
        full, _ = model(torch.cat([x, token[:, None]], dim=1))
        torch.testing.assert_close(y, full[:, -1], rtol=2e-5, atol=1e-5)
    print(
        {"loss": loss.item(), "output": tuple(y.shape), "cache": tuple(cache[0].shape)}
    )


if __name__ == "__main__":
    main()
