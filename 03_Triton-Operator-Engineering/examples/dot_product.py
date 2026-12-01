import torch
import triton
import triton.language as tl


@triton.jit
def dot_partials(X, Y, Partial, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    x = tl.load(X + offsets, mask=offsets < n, other=0.0)
    y = tl.load(Y + offsets, mask=offsets < n, other=0.0)

    tl.store(Partial + pid, tl.sum(x * y, axis=0))


@triton.jit
def sum_partials(Partial, Out, count, WIDTH: tl.constexpr):
    offsets = tl.arange(0, WIDTH)
    values = tl.load(Partial + offsets, mask=offsets < count, other=0.0)
    tl.store(Out, tl.sum(values, axis=0))


def dot_two_stage(x, y):
    if x.ndim != 1 or y.shape != x.shape or not 1 <= x.numel() <= 4096:
        raise ValueError("expected two vectors of equal length between 1 and 4096")
    if not x.is_cuda or x.device != y.device:
        raise ValueError("expected both inputs on the same GPU")
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("expected float32 inputs")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("expected contiguous vectors")

    block = 4
    count = triton.cdiv(x.numel(), block)

    with torch.cuda.device(x.device):
        partial = torch.empty(count, dtype=x.dtype, device=x.device)
        out = torch.empty((), dtype=x.dtype, device=x.device)

        dot_partials[(count,)](x, y, partial, x.numel(), BLOCK=block)
        sum_partials[(1,)](
            partial,
            out,
            count,
            WIDTH=triton.next_power_of_2(count),
        )

    return out


if __name__ == "__main__":
    x = torch.arange(1, 10, dtype=torch.float32, device="cuda")
    y = x.new_tensor([2, -1, 0, 3, 1, 2, -2, 1, 2])

    for n in (1, 4, 5, 9):
        actual = dot_two_stage(x[:n], y[:n])
        torch.testing.assert_close(actual, torch.dot(x[:n], y[:n]))

    long_x = torch.arange(4096, dtype=torch.float32, device="cuda") % 7
    torch.testing.assert_close(dot_two_stage(long_x, long_x), torch.dot(long_x, long_x))

    print(dot_two_stage(x, y).item())  # Expected: 41.0
