import time
import multiprocessing as mp
import typing
from multiprocessing.pool import MapResult
import math

import tqdm
from p_tqdm import p_map


def show_process_bar_for_map_async(map_result: MapResult[Any], chunksize: int) -> None:
    """Displays a progress bar for a `multiprocessing.pool.MapResult` object.
    https://github.com/GFZ/EL_PASO/blob/328287b4a2a871ddaec11cdc224972264a7c58dd/el_paso/utils.py#L245

    This function creates a `tqdm` progress bar that tracks the completion of
    a parallel map operation. It polls the `MapResult`'s internal state to
    update the progress bar until the operation is complete.

    Parameters:
        map_result (MapResult): The result object from `Pool.map_async()`.
        chunksize (int): The chunk size used in the `map_async` call.
    """
    init = typing.cast("int", map_result._number_left) * chunksize  # type: ignore[reportUnknownMemberType] # noqa: SLF001
    with tqdm.tqdm(total=init) as t:
        while True:
            if map_result.ready():
                break
            t.n = init - map_result._number_left * chunksize  # type: ignore[reportUnknownMemberType] # noqa: SLF001
            t.refresh()
            time.sleep(1)


def heavy_computation(n: int) -> float:
    """CPU-bound workload for benchmarking."""
    s = 0.0
    for i in range(1, n):
        s += math.sin(i) ** 2 + math.cos(i) ** 2
    return s


def benchmark_custom_map(func, data, chunksize=4, nproc=4):
    start = time.perf_counter()
    with mp.Pool(processes=nproc) as pool:
        result = pool.map_async(func, data, chunksize=chunksize)
        show_process_bar_for_map_async(result, chunksize)
        output = result.get()
    end = time.perf_counter()
    return output, end - start


def benchmark_p_tqdm(func, data, nproc=4):
    start = time.perf_counter()
    output = p_map(func, data, num_cpus=nproc, desc="p_tqdm")
    end = time.perf_counter()
    return output, end - start


if __name__ == "__main__":
    N = 10000 * 5
    data = list(range(N))
    nproc = 6
    chunksize = 60

    print(f"Benchmarking with {nproc} processes, {N} tasks\n")

    print("Running custom map_async implementation...")
    _, t_custom = benchmark_custom_map(
        heavy_computation, data, chunksize=chunksize, nproc=nproc
    )
    print(f"Custom map_async time: {t_custom:.2f} s\n")

    print("Running p_tqdm implementation...")
    _, t_ptqdm = benchmark_p_tqdm(heavy_computation, data, nproc=nproc)
    print(f"p_tqdm time: {t_ptqdm:.2f} s\n")
