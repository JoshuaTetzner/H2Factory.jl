function H2Factory._assembleblocks!(
    matrix::H2Factory.GPUBEASTKernelMatrix, blocks, rows, columns, scheduler, pbar
)
    isempty(blocks) && return blocks
    _beastcudaext().gpu_batched_blockassemble!(
        blocks, matrix.blockassemblers, rows, columns
    )
    next!(pbar; step=length(blocks))
    return blocks
end
