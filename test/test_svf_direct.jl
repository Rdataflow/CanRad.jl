# Tests of the direct SVF method on synthetic terrain and canopy with known results.
# They need no input files.

using CanRad, Test, Statistics

"Grid of `f(x, y)`, centred on (0, 0)."
function synthetic_grid(f, half_width, cellsize)
    axis = -half_width:cellsize:half_width
    return RegularGrid(Float32[f(x, y) for x in axis, y in axis], Float32(-half_width), Float32(-half_width), Float32(cellsize))
end

terrain(f; half_width=300, cellsize=5) =
    TerrainLayer(synthetic_grid(f, half_width, cellsize), Float32(2cellsize), Float32(half_width - 10), 0f0)

"Homogeneous canopy on flat ground."
function flat_canopy(height, leaf_area; base=0, radius=60, opaque=false, surface=false)
    top = synthetic_grid((x, y) -> height, 80, 1)
    return CanopyLayer(top, fill(Float32(base), size(top.values)), fill(Float32(leaf_area), size(top.values)),
        Float32(radius), 4f0, opaque, surface)
end

# columns are x, y, eye level over near terrain, eye level over far terrain, ground level
points_at(xy...; eye=0.5) = reduce(hcat, [[x, y, eye, eye, 0.0] for (x, y) in xy])

planar(svf, layer, point) = svf[1, layer, point]
hemi(svf, layer, point) = svf[2, layer, point]

@testset "direct SVF" begin

    @testset "weights" begin
        for kind in (:planar, :hemi)
            @test sum(CanRad.ring_weights(kind)) ≈ 1 atol=1e-5
        end
    end

    @testset "rasterise" begin
        # cells in arbitrary order, one missing
        x, y, z = [12.0, 11.0, 11.0], [20.0, 20.0, 21.0], [3.0, 1.0, 2.0]
        grid = CanRad.rasterise(x, y, z, 1.0, (10.0, 20.0))
        @test (grid.x_origin, grid.y_origin, grid.cellsize) == (1f0, 0f0, 1f0)
        @test isequal(grid.values, Float32[1 2; 3 NaN])
    end

    @testset "terrain" begin
        centre = points_at((0, 0))

        svf = calc_svf_direct(centre, [false], terrain((x, y) -> 0), nothing, ())
        @test planar(svf, 1, 1) ≈ 1 atol=1e-4
        @test hemi(svf, 1, 1) ≈ 1 atol=1e-4

        # in a cone-shaped bowl the horizon is equally high all around, with an exact solution
        for horizon_angle in (10, 30, 60)
            # (start at 20 m, because a coarse grid cannot resolve the tip of the cone)
            bowl = TerrainLayer(synthetic_grid((x, y) -> tand(horizon_angle) * hypot(x, y), 100, 1), 20f0, 90f0, 0f0)
            svf = calc_svf_direct(points_at((0, 0); eye=0), [false], bowl, nothing, ())
            @test planar(svf, 1, 1) ≈ cosd(horizon_angle)^2 atol=0.01
            @test hemi(svf, 1, 1) ≈ 1 - sind(horizon_angle) atol=0.015
        end

        # a cliff closer than the inner radius of the far terrain still counts if its top is further away
        cliff = synthetic_grid((x, y) -> x > 100 ? 400 : 0, 1000, 10)
        far = TerrainLayer(cliff, 250f0, 900f0, 0f0)
        svf = calc_svf_direct(centre, [false], nothing, far, ())
        @test planar(svf, 1, 1) < 0.65

        # missing terrain is ignored
        with_gap = terrain((x, y) -> x > 50 ? NaN : 0)
        svf = calc_svf_direct(centre, [false], with_gap, nothing, ())
        @test planar(svf, 1, 1) ≈ 1 atol=1e-4
    end

    @testset "canopy" begin
        flat = terrain((x, y) -> 0)
        centre = points_at((0, 0))
        svf_below(canopy; points=centre, kw...) = calc_svf_direct(points, trues(size(points, 2)), flat, nothing, (canopy,); kw...)

        # canopy without leaves is transparent
        svf = svf_below(flat_canopy(20, 0))
        @test planar(svf, 2, 1) ≈ planar(svf, 1, 1) atol=1e-4

        # more leaf area or taller canopy means less sky
        @test issorted([planar(svf_below(flat_canopy(20, density)), 2, 1) for density in (0.01, 0.05, 0.2, 1.0)], rev=true)
        @test issorted([planar(svf_below(flat_canopy(height, 0.1)), 2, 1) for height in (2, 10, 25)], rev=true)

        # so do the opaque and surface points
        plain = planar(svf_below(flat_canopy(20, 0.05)), 2, 1)
        @test planar(svf_below(flat_canopy(20, 0.05; opaque=true)), 2, 1) < plain
        @test planar(svf_below(flat_canopy(20, 0.05; surface=true)), 2, 1) < plain

        # points outside the forest get the terrain value
        points = points_at((0, 0), (5, 5))
        svf = calc_svf_direct(points, [true, false], flat, nothing, (flat_canopy(20, 0.5),))
        @test planar(svf, 2, 1) < 0.9
        @test svf[:, 2, 2] == svf[:, 1, 2]

        # every canopy is independent of the others
        thin, dense = flat_canopy(20, 0.05), flat_canopy(20, 0.5)
        both = calc_svf_direct(centre, [true], flat, nothing, (thin, dense))
        @test both[:, 2, 1] == svf_below(thin)[:, 2, 1]
        @test both[:, 3, 1] == svf_below(dense)[:, 2, 1]

        # the result does not depend on the batches, and it is not random
        points = points_at([(x, y) for x in -4:2:4 for y in (0.0, 3.5)]...)
        canopy = flat_canopy(15, 0.1)
        reference = svf_below(canopy; points=points, batch_size=10)
        @test svf_below(canopy; points=points, batch_size=10) == reference
        @test svf_below(canopy; points=points, batch_size=3) == reference
    end

    @testset "settings" begin
        settings(; kw...) = SETTINGS(; time_zone=1, epsg_code=2056, svf_method="direct", kw...)
        @test_nowarn check_conflicts(settings(), FILEPATHS(), "c2r")
        @test_throws ErrorException check_conflicts(settings(calc_trans=true), FILEPATHS(), "c2r")
        @test_throws ErrorException check_conflicts(settings(save_images=true), FILEPATHS(), "c2r")
        @test_throws ErrorException check_conflicts(settings(buildings=true), FILEPATHS(), "t2r")
        @test_throws ErrorException check_conflicts(settings(), FILEPATHS(), "l2r")
        @test_throws ErrorException check_conflicts(settings(svf_method="unknown"), FILEPATHS(), "c2r")
        @test_throws ErrorException CanRad.svf_options(settings(svf_backend="gpu"))
        # RunCanRad passes these files
        @test FILEPATHS(; mrdf="mix_rate.tif", fcdf="forest_class.tif").mrdf == "mix_rate.tif"
    end

    @testset "missing leaf area" begin
        x, y = [0.0, 1.0, 2.0, 3.0], zeros(4)
        # nearest-neighbour search needs points that are not all on one line
        x, y = vcat(x, x), vcat(y, y .+ 1)
        values = [NaN, 1.0, 2.0, NaN, NaN, 1.0, 2.0, NaN]
        @test fill_gaps(x, y, values) == [1, 1, 2, 2, 1, 1, 2, 2]
        @test_throws ErrorException fill_gaps(x, y, fill(NaN, 8))
    end

end
