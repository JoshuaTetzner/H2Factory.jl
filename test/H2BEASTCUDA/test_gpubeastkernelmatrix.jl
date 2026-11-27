module TestGPUBEASTKernelMatrix

using Test
using CUDA, BEAST, CompScienceMeshes, H2Factory, H2Trees, BlockSparseMatrices
using LinearAlgebra
using SparseArrays
using OhMyThreads: SerialScheduler

@testset "GPU kernel blocks and near assembly against CPU" begin
    mesh = meshcuboid(1.0, 1.0, 1.0, 1.0)
    X = lagrangec0(mesh; order=1)
    Y = lagrangecxd0(mesh)
    @test numfunctions(X) != numfunctions(Y)
    operator = Helmholtz3D.singlelayer(; wavenumber=1.0)
    quadrature = BEAST.DoubleNumSauterQstrat(2, 2, 2, 2, 2, 2)
    # The normal path selects one idle device; additional devices are checked only
    # when explicitly supplied by the test runner.
    devices = get(ENV, "H2FACTORY_TEST_GPU_DEVICES", "")
    data = if isempty(devices)
        H2Factory.GPUMatrixData(quadrature)
    else
        H2Factory.GPUMatrixData(quadrature; devices=parse.(Int, split(devices, ',')))
    end

    for trial in (X, Y)
        cpu = H2Factory.buildkernelmatrix(operator, X, trial, quadrature)
        gpu = H2Factory.buildkernelmatrix(operator, X, trial, data)
        @test gpu isa H2Factory.GPUBEASTKernelMatrix{ComplexF64}
        @test size(gpu) == size(cpu)
        @test size(gpu, 2) == numfunctions(trial)

        rows, columns = [3, 1], [4, 2, 1]
        reference = zeros(ComplexF64, length(rows), length(columns))
        cpu(reference, rows, columns)
        block = ones(ComplexF64, size(reference))
        gpu(block, rows, columns)
        @test block ≈ reference .+ 1 rtol = 1e-10 atol = 1e-12
        gpu(block, rows, columns)
        @test block ≈ 2 .* reference .+ 1 rtol = 1e-10 atol = 1e-12

        entry = zeros(ComplexF64, 1, 1)
        gpu(entry, rows[1], columns[1])
        @test entry[1, 1] ≈ reference[1, 1] rtol = 1e-10 atol = 1e-12
        deviceblock = CUDA.zeros(ComplexF64, size(reference))
        gpu(deviceblock, rows, columns)
        @test Array(deviceblock) ≈ reference rtol = 1e-10 atol = 1e-12

        typed = H2Factory.GPUBEASTKernelMatrix{ComplexF32}(operator, X, trial, data)
        block32 = zeros(ComplexF32, size(reference))
        typed(block32, rows, columns)
        @test eltype(typed) == ComplexF32
        @test block32 ≈ reference rtol = 1e-5 atol = 1e-7

        blockrows = [rows, [2], Int[]]
        blockcolumns = [columns, [3], [1]]
        for storage in (H2Factory.SparseStorage(), H2Factory.BlockSparseStorage())
            expected = H2Factory.assembleblocks(
                cpu, blockrows, blockcolumns, storage, SerialScheduler()
            )
            actual = H2Factory.assembleblocks(
                gpu, blockrows, blockcolumns, storage, SerialScheduler()
            )
            @test actual * ones(size(gpu, 2)) ≈ expected * ones(size(gpu, 2)) rtol = 1e-10 atol =
                1e-12
            empty = H2Factory.assembleblocks(
                gpu, Vector{Int}[], Vector{Int}[], storage, SerialScheduler()
            )
            @test size(empty) == size(gpu)
            @test iszero(empty * ones(size(gpu, 2)))
        end

        builder = TwoNTreeBuilder(; minhalfsize=0.5, minvalues=0)
        tree = if trial === X
            buildtree(X; builder=builder)
        else
            buildtree(X, trial; builder=BlockTreeBuilder(; test=builder, trial=builder))
        end
        interaction = H2Factory.InteractionStrategy()
        for storage in (H2Factory.SparseStorage(), H2Factory.BlockSparseStorage())
            expected = H2Factory.assemblenearinteractions(
                cpu, tree, H2Factory.AssemblyStrategy(quadrature, storage), interaction
            )
            actual = H2Factory.assemblenearinteractions(
                operator,
                X,
                trial,
                tree,
                H2Factory.AssemblyStrategy(data, storage),
                interaction,
            )
            x = ones(size(gpu, 2))
            @test actual * x ≈ expected * x rtol = 1e-10 atol = 1e-12
        end
    end
end

end # module TestGPUBEASTKernelMatrix
