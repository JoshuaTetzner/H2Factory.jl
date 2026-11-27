# Ignore contexts belonging to this process so repeated builds can reuse their devices.
function _select_free_devices(n::Int)
    self = getpid()
    devices = Int[
        i for i in 0:(CUDA.ndevices() - 1) if
        all(==(self), keys(CUDA.NVML.compute_processes(CUDA.NVML.Device(i))))
    ]
    length(devices) >= n || throw(
        ArgumentError(
            "requested $n free GPU device(s), only $(length(devices)) are available"
        ),
    )
    return devices[1:n]
end

function H2Factory.GPUBEASTKernelMatrix{T}(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    data::H2Factory.GPUMatrixData,
) where {T}
    ext = _beastcudaext()
    devices = isnothing(data.devices) ? _select_free_devices(data.ndevices) : data.devices
    blockassemblers = ext.gpu_blockassemblers(
        operator, testspace, trialspace; quadstrat=data.quadstrat, devices=devices
    )
    return H2Factory.GPUBEASTKernelMatrix{T}(
        blockassemblers, numfunctions(testspace), numfunctions(trialspace)
    )
end

function H2Factory.GPUBEASTKernelMatrix(
    operator::BEAST.IntegralOperator,
    testspace::BEAST.Space,
    trialspace::BEAST.Space,
    data::H2Factory.GPUMatrixData,
)
    T = BEAST.scalartype(operator, testspace, trialspace)
    return H2Factory.GPUBEASTKernelMatrix{T}(operator, testspace, trialspace, data)
end

_blockindices(index::Integer) = index:index
_blockindices(indices) = indices

function (matrix::H2Factory.GPUBEASTKernelMatrix)(block, rows, columns)
    assembler = first(matrix.blockassemblers)
    CUDA.device!(assembler.device)
    # BEAST overwrites its destination; the kernel-matrix call must accumulate.
    values = similar(block)
    assembler(values, _blockindices(rows), _blockindices(columns))
    block .+= values
    return nothing
end
