module H2BEASTCUDA

using H2Factory
using BEAST
using CUDA
using ProgressMeter: next!

function _beastcudaext()
    ext = Base.get_extension(BEAST, :BEASTCUDAExt)
    isnothing(ext) && throw(
        ArgumentError(
            "GPUMatrixData requires a BEAST version providing BEASTCUDAExt block assembly.",
        ),
    )
    return ext
end

include("kernelmatrix.jl")
include("nearinteractions.jl")

end # module H2BEASTCUDA
