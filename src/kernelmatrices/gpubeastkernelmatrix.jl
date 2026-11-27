"""
    GPUMatrixData(quadstrat; ndevices=nothing, devices=nothing)

Select GPU evaluation of BEAST kernel entries through [`AssemblyStrategy`](@ref).
Requires BEAST and CUDA, including BEAST's `BEASTCUDAExt` block assembly support.

`quadstrat` is a GPU-supported BEAST quadrature strategy. `ndevices` defaults to one,
or to `length(devices)` when explicit CUDA device ids are supplied. If both are given,
they must agree. Without `devices`, construction of the kernel matrix selects
`ndevices` GPUs without compute processes other than the current process.
"""
struct GPUMatrixData{Q}
    quadstrat::Q
    ndevices::Int
    devices::Union{Nothing,Vector{Int}}

    function GPUMatrixData(quadstrat; ndevices::Union{Int,Nothing}=nothing, devices=nothing)
        if devices !== nothing
            if ndevices !== nothing && ndevices != length(devices)
                throw(ArgumentError("ndevices must match length(devices)"))
            end
            ndevices = length(devices)
        elseif ndevices === nothing
            ndevices = 1
        end
        ndevices > 0 || throw(ArgumentError("ndevices must be positive"))
        return new{typeof(quadstrat)}(quadstrat, ndevices, devices)
    end
end

"""
    GPUBEASTKernelMatrix{T,A} <: AbstractKernelMatrix{T}
    GPUBEASTKernelMatrix{T}(operator, testspace, trialspace, data::GPUMatrixData)
    GPUBEASTKernelMatrix(operator, testspace, trialspace, data::GPUMatrixData)

BEAST kernel matrix evaluated on the GPUs selected by `data`. Requires BEAST and CUDA
to load the H2BEASTCUDA extension, and a BEAST version providing `BEASTCUDAExt`.

Like [`BEASTKernelMatrix`](@ref), the scalar type defaults to
`BEAST.scalartype(operator, testspace, trialspace)`; an explicit `T` selects the stored
type. One block assembler per device is built once on construction. Individual block
calls accumulate using the first device; near assembly batches blocks over all devices.
The assembled near matrix uses the storage selected by the assembly strategy.
"""
struct GPUBEASTKernelMatrix{T,A} <: AbstractKernelMatrix{T}
    blockassemblers::A
    nrows::Int
    ncolumns::Int

    function GPUBEASTKernelMatrix{T}(
        blockassemblers, nrows::Integer, ncolumns::Integer
    ) where {T}
        isempty(blockassemblers) &&
            throw(ArgumentError("at least one GPU assembler is required"))
        return new{T,typeof(blockassemblers)}(blockassemblers, nrows, ncolumns)
    end
end

Base.size(matrix::GPUBEASTKernelMatrix) = (matrix.nrows, matrix.ncolumns)

function GPUBEASTKernelMatrix(operator, testspace, trialspace, ::GPUMatrixData)
    return throw(
        ArgumentError(
            "GPUMatrixData requires BEAST and CUDA. Load both to enable H2BEASTCUDA."
        ),
    )
end
