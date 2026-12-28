using DelimitedFiles, NCDatasets, CanRad, Statistics, Test

println("Packages compiled")

include("test_svf_direct.jl")

cwd = pwd()

cd(dirname(pathof(CanRad)))
cd("../testset")
datdir = pwd()

ptsf  = "test_pts.txt"

# separate from the other outputs, because S2R needs the images of C2R
direct_dir = joinpath(datdir,"Output_tests_direct")

bmk_dd = readdlm(joinpath(datdir,"real_HPs","info.txt"),header=true)[1][:,4]

# switch a settings dictionary to SVF only, without images
function use_direct_svf!(par_in)
    par_in["svf_method"] = "direct"
    par_in["calc_swr"] = 0
    for name in ("calc_trans","save_images","make_pngs","save_horizon")
        par_in[name] = false
    end
end

read_svf(dir,name) = Dataset(ds -> ds[name][:].*0.01,joinpath(dir,"Output_testset.nc"))

@testset "all_models" begin

    for model in ["T2R","C2R","L2R","S2R"]

        println("Testing $(model) ...")

        setf       = joinpath(datdir,model*"_settings_test.jl")

        include(setf)

        pts = readdlm(ptsf)

        exdir      = joinpath(datdir,"Output_tests_"*model)

        if model == "T2R"

            dat_in, par_in = ter2rad_settings(datdir)
            ter2rad!(pts,dat_in,par_in,exdir,"T2R test")

            ncds = Dataset(joinpath(exdir,"Output_testset.nc"))
            tst_dd = ncds["svf_planar_terrain"][:].*0.01
            close(ncds)

            @test 14.2 < sum(tst_dd) < 14.3 # vf of images is 0.95

            # the direct method gives the same SVF without images
            dat_in, par_in = ter2rad_settings(datdir)
            use_direct_svf!(par_in)
            ter2rad!(pts,dat_in,par_in,direct_dir,"T2R direct test")
            @test maximum(abs.(read_svf(direct_dir,"svf_planar_terrain") .- tst_dd)) <= 0.011 # both are rounded to 0.01

        elseif model == "C2R"

            dat_in, par_in = chm2rad_settings(datdir)
            chm2rad!(pts,dat_in,par_in,exdir,"C2R test")

            ncds = Dataset(joinpath(exdir,"Output_testset.nc"))
            tst_dd = ncds["svf_planar_evergreen"][:].*0.01
            close(ncds)

            # test rmse is <0.05
            @test sum(sqrt.((tst_dd .- bmk_dd).^2))/size(pts,1) < 0.05

            # the direct method gives the same SVF without images
            dat_in, par_in = chm2rad_settings(datdir)
            use_direct_svf!(par_in)
            chm2rad!(pts,dat_in,par_in,direct_dir,"C2R direct test")
            @test maximum(abs.(read_svf(direct_dir,"svf_planar_evergreen") .- tst_dd)) <= 0.03
            @test sqrt(mean((read_svf(direct_dir,"svf_planar_evergreen") .- tst_dd).^2)) < 0.01

        elseif model == "L2R"

            GC.gc()
            if (Sys.free_memory()/2^20) < 12000
                @warn "not enough available RAM to test L2R . . .  skipping test "
                continue
            end

            dat_in, par_in = las2rad_settings(datdir)
            las2rad!(pts,dat_in,par_in,exdir,"L2R test")

            ncds = Dataset(joinpath(exdir,"Output_testset.nc"))
            tst_dd = ncds["svf_planar_evergreen"][:].*0.01
            close(ncds)

            # test rmse is <0.05
            @test sum(sqrt.((tst_dd .- bmk_dd).^2))/size(pts,1) < 0.05

        elseif model == "S2R"

            par_in = shi2rad_settings()
            shif = joinpath(datdir,"Output_tests_C2R","SHIs_testset.nc")
            shi2rad!(shif::String,par_in,exdir)
            # checks the output file is created
            @test isfile(joinpath(exdir,"Output_testset.nc"))

                
        end

        println(". . . done")

    end

end

cd(cwd)

for model in ["T2R","C2R","L2R","S2R","direct"]
    rm(joinpath(datdir,"Output_tests_"*model),force=true,recursive=true)
end

