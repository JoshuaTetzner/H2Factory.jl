# Optional GPU correctness tests. Run this file in an environment providing H2Factory,
# BEAST with BEASTCUDAExt, CUDA, CompScienceMeshes, H2Trees and BlockSparseMatrices.
module TestH2BEASTCUDAGroup

using Test
using CUDA, BEAST

@testset verbose = true "H2BEASTCUDA" begin
    if CUDA.functional() && !isnothing(Base.get_extension(BEAST, :BEASTCUDAExt))
        include("test_gpubeastkernelmatrix.jl")
    else
        @test_skip false
    end
end

end # module TestH2BEASTCUDAGroup
