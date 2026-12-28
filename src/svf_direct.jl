# Direct sky-view factor (SVF) calculation, without painting hemispherical images.
#
# The image-based method draws random canopy points into a 1000 x 1000 pixel image and counts
# sky pixels. The direct method keeps the same geometry (terrain horizon, canopy rings, canopy
# transmissivity per 0.5 deg azimuth x 1 deg zenith bin) but computes the *expected* sky fraction
# of every bin analytically. It is deterministic, needs no KD-tree, and runs as
# KernelAbstractions.jl kernels on the CPU (multi-threaded) or on a GPU.
#
# Steps for each batch of points:
#   1. horizon_kernel!      terrain horizon per 1 deg azimuth, by marching over the terrain grids
#   2. terrain_svf_kernel!  SVF of the terrain alone
#   3. canopy_depth_kernel! canopy optical depth per direction, from rings of canopy cells
#   4. canopy_svf_kernel!   expected sky fraction, including the overlap of painted points
#
# All angles are zenith angles (0 deg = overhead, 90 deg = horizontal) in degrees, and azimuths
# are mathematical angles in radians. Kernels use Float32, with coordinates relative to a local
# origin so that national grid coordinates do not lose precision.

const N_HORIZON = 360                       # terrain horizon azimuths
const N_AZIMUTH = 720                       # canopy azimuth bins
const N_ZENITH  = 90                        # canopy zenith bins
const AZIMUTH_STEP = Float32(2pi / N_AZIMUTH)
const DEGREES = Float32(180 / pi)

const IMAGE_RADIUS = 500                    # pixels, as in CANRAD()
const PIXELS_PER_DEGREE = IMAGE_RADIUS / 90

# Number of pixels that fillmat! paints per point in the image-based method
const CANOPY_POINT_PIXELS  = 30
const SURFACE_POINT_PIXELS = 20
const OPAQUE_POINT_PIXELS  = 15

const OPAQUE_THICKNESS = 30f0               # canopy thicker than this (m) can be opaque
const HORIZON_WIDENING = 0.3f0              # deg, painted terrain points extend above the horizon
const DISTANCE_GROWTH  = 0.02f0             # far-terrain step length relative to distance

# Parts of a direction bin that locate canopy surface points; their product must be at most 32
const SUB_AZIMUTH = 4
const SUB_ZENITH  = 8

# Zenith positions inside a 1 deg bin at which the point overlap is evaluated
const OVERLAP_POSITIONS = (0.25, 0.75)

################################################################################
# Input data

"""
    RegularGrid(values, x_origin, y_origin, cellsize)

Raster on a regular grid. `values[ix, iy]` is the cell centred at
`(x_origin + (ix-1)*cellsize, y_origin + (iy-1)*cellsize)`. Missing cells are `NaN`.
"""
struct RegularGrid{A<:AbstractMatrix{Float32}}
    values::A
    x_origin::Float32
    y_origin::Float32
    cellsize::Float32
end
Adapt.@adapt_structure RegularGrid

"""
    rasterise(x, y, z, cellsize, origin)

Put scattered cell centres, as returned by `read_griddata_window`, back on a `RegularGrid`.
`origin` is the (x, y) that becomes (0, 0) in the kernels.
"""
function rasterise(x::AbstractVector, y::AbstractVector, z::AbstractVector, cellsize::Real, origin)

    x_min, x_max = extrema(x)
    y_min, y_max = extrema(y)
    n_x = round(Int, (x_max - x_min) / cellsize) + 1
    n_y = round(Int, (y_max - y_min) / cellsize) + 1

    values = fill(NaN32, n_x, n_y)
    for i in eachindex(x, y, z)
        values[round(Int, (x[i] - x_min) / cellsize) + 1, round(Int, (y[i] - y_min) / cellsize) + 1] = z[i]
    end

    return RegularGrid(values, Float32(x_min - origin[1]), Float32(y_min - origin[2]), Float32(cellsize))

end

"""
    TerrainLayer(elevation, start_distance, end_distance, distance_growth)

Terrain searched for the horizon between two 3D distances (m) from the camera. The step length is the ring width of
the image-based method, `sqrt(2) * cellsize`, or `distance_growth * distance` if that is longer.
"""
struct TerrainLayer{G<:RegularGrid}
    elevation::G
    start_distance::Float32
    end_distance::Float32
    distance_growth::Float32
end
Adapt.@adapt_structure TerrainLayer

"""
    CanopyLayer(top, base, leaf_area, radius, first_ring, opaque_if_thick, paint_surface)

Canopy in one phenological state. `top` and `base` are absolute elevations (m), `leaf_area` is the
leaf area volume density. `opaque_if_thick` and `paint_surface` select the two extra point sets
that the image-based method paints for needleleaf canopies.
"""
struct CanopyLayer{G<:RegularGrid,A<:AbstractMatrix{Float32}}
    top::G
    base::A
    leaf_area::A
    radius::Float32
    first_ring::Float32
    opaque_if_thick::Bool
    paint_surface::Bool
end
Adapt.@adapt_structure CanopyLayer

################################################################################
# Tables shared by all points

"""
    ring_weights(kind)

SVF weight of each 1 deg zenith bin. Like `calc_svf`, the weights are those of nine 10 deg rings,
in which all pixels count equally.
"""
function ring_weights(kind::Symbol)

    weights = Vector{Float32}(undef, N_ZENITH)
    for bin in 1:N_ZENITH
        ring = (bin - 1) ÷ 10
        inner, outer = 10ring, 10(ring + 1)
        ring_weight = kind == :planar ? sind(outer)^2 - sind(inner)^2 : cosd(inner) - cosd(outer)
        weights[bin] = ring_weight * (2bin - 1) / (100 * (2ring + 1))
    end

    return weights

end

"Radius (deg) of the disc that a point of `point_pixels` pixels paints."
painted_radius(point_pixels) = sqrt(point_pixels / pi) / PIXELS_PER_DEGREE

"Distance (deg) in the image between two directions."
image_distance(zenith_1, zenith_2, azimuth_difference) =
    hypot(zenith_1 * cos(azimuth_difference) - zenith_2, zenith_1 * sin(azimuth_difference))

"""
    canopy_overlap_table()

Probability that a canopy point, placed at random in its direction bin, paints a given pixel.

Returns `probability[azimuth_offset+1, neighbour, position, zenith_bin]` and `reach[zenith_bin]`,
the largest azimuth offset that matters. `neighbour` 1 to 3 are the points of the zenith bins one
above, at, and one below the pixel. As in `getPhiTht`, points are spread over +-1 azimuth bin.
"""
function canopy_overlap_table()

    radius = painted_radius(CANOPY_POINT_PIXELS)
    probability = zeros(Float32, N_AZIMUTH ÷ 2 + 1, 3, length(OVERLAP_POSITIONS), N_ZENITH)
    reach = zeros(Int32, N_ZENITH)
    samples = 0.05:0.1:0.95

    for bin in 1:N_ZENITH, (p, position) in enumerate(OVERLAP_POSITIONS), neighbour in 1:3
        pixel_zenith = bin - 1 + position
        point_zenith = bin - 3 + neighbour                # points lie in [point_zenith, point_zenith + 1]
        1 <= point_zenith <= N_ZENITH || continue
        for offset in 0:N_AZIMUTH ÷ 2
            hits = count(image_distance(point_zenith + s, pixel_zenith, (offset + 2t - 1) * AZIMUTH_STEP) <= radius
                         for s in samples, t in samples)
            hits == 0 && continue
            probability[offset+1, neighbour, p, bin] = hits / length(samples)^2
            reach[bin] = max(reach[bin], offset)
        end
    end

    return probability, reach

end

"""
    surface_cover_table()

Where a canopy surface point must lie to paint a given pixel.

Surface points are not random but follow the outlines of trees, so their positions are kept. Each
direction bin is divided into `SUB_AZIMUTH` x `SUB_ZENITH` parts, stored as the bits of a `UInt32`
(see `surface_bit`). `cover[side, azimuth_offset+1, neighbour, position, zenith_bin]` has the bits
set whose points paint the pixel. The pixel is at the lower edge of azimuth bin `a`; side 1 is bin
`a + offset` and side 2 is bin `a - 1 - offset`.
"""
function surface_cover_table()

    radius = painted_radius(SURFACE_POINT_PIXELS)
    cover = zeros(UInt32, 2, N_AZIMUTH ÷ 2, 3, length(OVERLAP_POSITIONS), N_ZENITH)
    reach = zeros(Int32, N_ZENITH)

    for bin in 1:N_ZENITH, (p, position) in enumerate(OVERLAP_POSITIONS), neighbour in 1:3
        pixel_zenith = bin - 1 + position
        lower_zenith = bin - 3 + neighbour
        0 <= lower_zenith < N_ZENITH || continue
        for offset in 0:N_AZIMUTH ÷ 2 - 1, i in 0:SUB_AZIMUTH-1, j in 0:SUB_ZENITH-1
            zenith  = lower_zenith + (j + 0.5) / SUB_ZENITH
            azimuth = (offset + (i + 0.5) / SUB_AZIMUTH) * AZIMUTH_STEP
            image_distance(zenith, pixel_zenith, azimuth) <= radius || continue
            cover[1, offset+1, neighbour, p, bin] |= surface_bit(i, j)
            cover[2, offset+1, neighbour, p, bin] |= surface_bit(SUB_AZIMUTH - 1 - i, j)
            reach[bin] = max(reach[bin], offset)
        end
    end

    return cover, reach

end

"Bit of the part of a direction bin with azimuth index `i` and zenith index `j`, both from 0."
@inline surface_bit(i, j) = UInt32(1) << unsafe_trunc(UInt32, i * SUB_ZENITH + j)

"""
    azimuth_strides(reach)

Every how many azimuth bins the overlap is evaluated. Close to the zenith each point covers many
azimuth bins, so neighbouring bins give nearly the same result and sampling them is enough.
"""
azimuth_strides(reach) = Int32[r >= 128 ? 16 : r >= 64 ? 8 : r >= 32 ? 4 : r >= 16 ? 2 : 1 for r in reach]

"Tables that `canopy_svf_kernel!` needs."
function canopy_tables()
    canopy_overlap, canopy_reach = canopy_overlap_table()
    surface_cover, surface_reach = surface_cover_table()
    return (; canopy_overlap, canopy_reach, surface_cover, surface_reach, strides=azimuth_strides(canopy_reach),
        weights_planar=ring_weights(:planar), weights_hemi=ring_weights(:hemi))
end

"Number of image pixels in one canopy direction bin (0.5 deg azimuth x 1 deg zenith)."
@inline pixels_per_bin(bin) = (bin - 0.5f0) * Float32(PIXELS_PER_DEGREE^2) * AZIMUTH_STEP

################################################################################
# Geometry helpers

"Length of a vector. Faster than `hypot`, whose protection against overflow is not needed here."
@inline magnitude(a, b) = sqrt(a * a + b * b)

"Zenith angle (deg) of a target, not lower than the horizontal."
@inline zenith_angle(distance, height) = min(90f0, 90f0 - atan(height, distance) * DEGREES)

"Bilinear interpolation, or `NaN` outside the grid and next to missing cells."
@inline function interpolate(grid::RegularGrid, x, y)

    n_x, n_y = size(grid.values)
    column = (x - grid.x_origin) / grid.cellsize + 1
    row    = (y - grid.y_origin) / grid.cellsize + 1
    (1 <= column < n_x && 1 <= row < n_y) || return NaN32

    i, j = unsafe_trunc(Int32, column), unsafe_trunc(Int32, row)
    u, v = column - i, row - j
    values = grid.values

    return @inbounds (1 - v) * ((1 - u) * values[i, j] + u * values[i+1, j]) +
                     v * ((1 - u) * values[i, j+1] + u * values[i+1, j+1])

end

"Steepest slope (height / distance) seen along one azimuth."
@inline function steepest_slope(terrain::TerrainLayer, x, y, eye_level, direction_x, direction_y)

    ring_width = Float32(sqrt(2)) * terrain.elevation.cellsize
    # sample at the centres of the rings that the image-based method uses
    distance = rem(terrain.start_distance + ring_width / 2, ring_width, RoundDown)
    distance < 0.1f0 * ring_width && (distance += ring_width)
    slope = 0f0
    while distance < terrain.end_distance
        height = interpolate(terrain.elevation, x + distance * direction_x, y + distance * direction_y) - eye_level
        # The search range applies to the 3D distance, which matters below cliffs.
        # Comparisons are false for NaN, so gaps in the terrain are skipped.
        if terrain.start_distance <= magnitude(distance, height) < terrain.end_distance && height > slope * distance
            slope = height / distance
        end
        distance += max(ring_width, terrain.distance_growth * distance)
    end

    return slope

end

"Visible share of a 1 deg zenith bin above the horizon."
@inline visible_share(horizon, bin) = clamp(horizon - (bin - 1), 0f0, 1f0)

################################################################################
# Terrain kernels

# `points[:, p]` is (x, y, eye level over near terrain, eye level over far terrain)
@kernel function horizon_kernel!(horizon, @Const(points), near_terrain, far_terrain)

    azimuth_index, p = @index(Global, NTuple)
    azimuth = -Float32(pi) + (azimuth_index - 1) * Float32(2pi / N_HORIZON)
    direction_y, direction_x = sincos(azimuth)

    @inbounds begin
        x, y, eye_near, eye_far = points[1, p], points[2, p], points[3, p], points[4, p]
        slope = 0f0
        if near_terrain !== nothing
            slope = max(slope, steepest_slope(near_terrain, x, y, eye_near, direction_x, direction_y))
        end
        if far_terrain !== nothing
            slope = max(slope, steepest_slope(far_terrain, x, y, eye_far, direction_x, direction_y))
        end
        horizon[azimuth_index, p] = 90f0 - atan(slope) * DEGREES - (slope > 0) * HORIZON_WIDENING
    end

end

@kernel function terrain_svf_kernel!(svf, @Const(horizon), @Const(weights_planar), @Const(weights_hemi))

    p = @index(Global)
    planar, hemi = 0f0, 0f0
    @inbounds begin
        for azimuth in 1:N_HORIZON, bin in 1:N_ZENITH
            visible = visible_share(horizon[azimuth, p], bin)
            planar += weights_planar[bin] * visible
            hemi   += weights_hemi[bin] * visible
        end
        svf[1, p] = planar / N_HORIZON
        svf[2, p] = hemi / N_HORIZON
    end

end

################################################################################
# Canopy kernels
#
# Canopy cells are sorted into rings by their 3D distance from the camera. Within a ring, zenith
# angle and leaf area are interpolated linearly over azimuth, as in calcThickness!. Rings are
# stored as linked lists: first_cell[ring] starts a list that continues with next_cell[cell].

const N_EDGE = 6    # values kept per azimuth bin while a ring is interpolated
# edge[1:3, a] = azimuth, first value, second value of the cell with the largest azimuth in bin a
# edge[4:6, a] = the same for the cell with the smallest azimuth in bin a

"Workspace for one batch of points. The last dimension is always the point."
struct CanopyWorkspace{I2<:AbstractMatrix{Int32},I3<:AbstractArray{Int32,3},F3<:AbstractArray{Float32,3},U3<:AbstractArray{UInt32,3}}
    first_cell::I3          # [ring, 1 = canopy top / 2 = canopy base, point]
    next_cell::I3           # [cell, 1 = canopy top / 2 = canopy base, point]
    next_filled::I2         # [azimuth, point]
    edge::F3                # [N_EDGE, azimuth, point]
    ring_values::F3         # [azimuth, 1 = top zenith / 2 = leaf area / 3 = base zenith, point]
    optical_depth::F3       # [zenith, azimuth, point], turned into transmissivity at the end
    thickness::F3           # [zenith, azimuth, point], canopy crossed (m)
    surface_points::U3      # [zenith, azimuth, point], occupied parts of each bin, see surface_bit
end
Adapt.@adapt_structure CanopyWorkspace

function CanopyWorkspace(backend, n_cells::Integer, n_rings::Integer, n_points::Integer)
    floats(dims...) = KernelAbstractions.allocate(backend, Float32, dims..., n_points)
    integers(dims...) = KernelAbstractions.allocate(backend, Int32, dims..., n_points)
    return CanopyWorkspace(integers(n_rings, 2), integers(n_cells, 2), integers(N_AZIMUTH),
        floats(N_EDGE, N_AZIMUTH), floats(N_AZIMUTH, 3), floats(N_ZENITH + 2, N_AZIMUTH),
        floats(N_ZENITH + 2, N_AZIMUTH),
        KernelAbstractions.allocate(backend, UInt32, N_ZENITH, N_AZIMUTH, n_points))
end

ring_width(canopy::CanopyLayer) = Float32(sqrt(2)) * canopy.top.cellsize

"Number of rings; matches `length(first_ring:ring_width:radius) - 1`."
ring_count(canopy::CanopyLayer) = floor(Int32, (canopy.radius - canopy.first_ring) / ring_width(canopy))

"Largest cell offset between a point and the canopy cells inside the search radius."
window_reach(canopy::CanopyLayer) = ceil(Int32, canopy.radius / canopy.top.cellsize) + Int32(1)

"Ring of a 3D distance, or 0 if it is in none."
@inline function ring_index(canopy, n_rings, distance)
    ring = floor((distance - canopy.first_ring) / ring_width(canopy))
    return 0 <= ring < n_rings ? unsafe_trunc(Int32, ring) + Int32(1) : Int32(0)
end

"Azimuth bin whose lower edge is at or before `azimuth`."
@inline azimuth_bin(azimuth) = clamp(unsafe_trunc(Int32, (azimuth + Float32(pi)) / AZIMUTH_STEP) + Int32(1), Int32(1), Int32(N_AZIMUTH))

"Raster indices of a cell in the window around a point. y varies fastest, as in `read_griddata_window`."
@inline function window_cell(cell, centre_i, centre_j, reach)
    width = 2reach + Int32(1)
    return centre_i - reach + (cell - Int32(1)) ÷ width, centre_j - reach + (cell - Int32(1)) % width
end

"""
Interpolate the cells of one ring over azimuth, at the lower edge of each azimuth bin.

`edge` holds the cells of the ring. Bins that are not between two cells get 90 deg (no canopy).
If `periodic`, the ring continues across +-180 deg in the way calcCHM_Ptrans! does it for the canopy
top: cells at positive azimuths are repeated one turn lower, the others one turn higher.
The second value is only interpolated for periodic rings.
"""
@inline function interpolate_ring!(ring_values, edge, next_filled, p, column, periodic)

    full_turn = Float32(2pi)
    first_filled, last_filled = Int32(0), Int32(0)
    @inbounds begin
        following = Int32(0)
        for a in Int32(N_AZIMUTH):Int32(-1):Int32(1)
            if edge[4, a, p] < Inf32
                following = a
                last_filled == 0 && (last_filled = a)
                first_filled = a
            end
            next_filled[a, p] = following
        end
        first_filled == 0 && return false
        # calcThickness! ignores the canopy base of rings with a single cell
        !periodic && first_filled == last_filled && edge[1, first_filled, p] == edge[4, first_filled, p] && return false

        repeat_lower  = periodic && edge[1, last_filled, p] > 0
        repeat_higher = periodic && edge[4, first_filled, p] <= 0
        previous = Int32(0)
        for a in Int32(1):Int32(N_AZIMUTH)
            azimuth = -Float32(pi) + (a - 1) * AZIMUTH_STEP
            following = next_filled[a, p]
            if (previous != 0 || repeat_lower) && (following != 0 || repeat_higher)
                left, left_turn   = previous == 0 ? (last_filled, -full_turn) : (previous, 0f0)
                right, right_turn = following == 0 ? (first_filled, full_turn) : (following, 0f0)
                left_azimuth  = edge[1, left, p] + left_turn
                right_azimuth = edge[4, right, p] + right_turn
                share = right_azimuth > left_azimuth ? (azimuth - left_azimuth) / (right_azimuth - left_azimuth) : 0f0
                ring_values[a, column, p] = edge[2, left, p] + share * (edge[5, right, p] - edge[2, left, p])
                if periodic
                    ring_values[a, column+1, p] = edge[3, left, p] + share * (edge[6, right, p] - edge[3, left, p])
                end
            else
                ring_values[a, column, p] = 90f0
                periodic && (ring_values[a, column+1, p] = 0f0)
            end
            edge[4, a, p] < Inf32 && (previous = a)
        end
    end

    return true

end

"""
Add one cell to the ring that is about to be interpolated.

Points on the canopy grid see many cells at exactly the same azimuth. calcThickness! sorts them by
cell number, so the last one counts to its right and the first one to its left. Cells arrive here
in descending order, which is why the comparisons are `>` and `<=`.
"""
@inline function add_to_edge!(edge, p, azimuth, first_value, second_value)
    a = azimuth_bin(azimuth)
    @inbounds begin
        if azimuth > edge[1, a, p]
            edge[1, a, p], edge[2, a, p], edge[3, a, p] = azimuth, first_value, second_value
        end
        if azimuth <= edge[4, a, p]
            edge[4, a, p], edge[5, a, p], edge[6, a, p] = azimuth, first_value, second_value
        end
    end
    return nothing
end

@inline function clear_edge!(edge, p)
    @inbounds for a in 1:N_AZIMUTH
        edge[1, a, p] = -Inf32
        edge[4, a, p] = Inf32
    end
    return nothing
end

@kernel function canopy_depth_kernel!(work, @Const(points), @Const(has_canopy), canopy, n_rings, reach)

    p = @index(Global)
    @inbounds if has_canopy[p]

        (; first_cell, next_cell, next_filled, edge, ring_values, optical_depth, thickness, surface_points) = work
        (; top, base, leaf_area) = canopy
        n_x, n_y = size(top.values)
        x, y, eye_level = points[1, p], points[2, p], points[3, p]
        ground_level = points[5, p]
        centre_i = unsafe_trunc(Int32, round((x - top.x_origin) / top.cellsize)) + Int32(1)
        centre_j = unsafe_trunc(Int32, round((y - top.y_origin) / top.cellsize)) + Int32(1)

        for a in 1:N_AZIMUTH
            ring_values[a, 3, p] = 90f0
            for zenith in 1:N_ZENITH+2
                optical_depth[zenith, a, p] = 0f0
                thickness[zenith, a, p] = 0f0
            end
            for zenith in 1:N_ZENITH
                surface_points[zenith, a, p] = UInt32(0)
            end
        end
        for ring in 1:n_rings
            first_cell[ring, 1, p] = 0
            first_cell[ring, 2, p] = 0
        end

        # sort the canopy cells into rings, separately for their top and their base
        for cell in Int32(1):(2reach + Int32(1))^2
            i, j = window_cell(cell, centre_i, centre_j, reach)
            (1 <= i <= n_x && 1 <= j <= n_y) || continue
            elevation = top.values[i, j]
            isnan(elevation) && continue
            distance_x = top.x_origin + (i - 1) * top.cellsize - x
            distance_y = top.y_origin + (j - 1) * top.cellsize - y
            horizontal = magnitude(distance_x, distance_y)
            magnitude(horizontal, elevation - ground_level) < canopy.radius || continue

            top_distance = magnitude(horizontal, elevation - eye_level)
            ring = ring_index(canopy, n_rings, top_distance)
            if ring > 0
                next_cell[cell, 1, p] = first_cell[ring, 1, p]
                first_cell[ring, 1, p] = cell
            end
            ring = ring_index(canopy, n_rings, magnitude(horizontal, base[i, j] - eye_level))
            if ring > 0
                next_cell[cell, 2, p] = first_cell[ring, 2, p]
                first_cell[ring, 2, p] = cell
            end

            # canopy surface points, which sharpen the tops of trees
            if canopy.paint_surface && top_distance >= 10 * ring_width(canopy)
                zenith = zenith_angle(horizontal, elevation - eye_level)
                if zenith < N_ZENITH
                    azimuth = (atan(distance_y, distance_x) + Float32(pi)) / AZIMUTH_STEP
                    a = min(unsafe_trunc(Int32, azimuth), Int32(N_AZIMUTH - 1))
                    bin = unsafe_trunc(Int32, zenith)
                    part_i = min(unsafe_trunc(Int32, (azimuth - a) * SUB_AZIMUTH), Int32(SUB_AZIMUTH - 1))
                    part_j = unsafe_trunc(Int32, (zenith - bin) * SUB_ZENITH)
                    surface_points[bin+1, a+1, p] |= surface_bit(part_i, part_j)
                end
            end
        end

        # add up the canopy crossed in each direction, from the outer ring inwards
        for ring in n_rings:Int32(-1):Int32(1)

            clear_edge!(edge, p)
            cell = first_cell[ring, 1, p]
            while cell != 0
                i, j = window_cell(cell, centre_i, centre_j, reach)
                distance_x = top.x_origin + (i - 1) * top.cellsize - x
                distance_y = top.y_origin + (j - 1) * top.cellsize - y
                add_to_edge!(edge, p, atan(distance_y, distance_x),
                    zenith_angle(magnitude(distance_x, distance_y), top.values[i, j] - eye_level), leaf_area[i, j])
                cell = next_cell[cell, 1, p]
            end
            interpolate_ring!(ring_values, edge, next_filled, p, 1, true) || continue

            # a ring without base cells keeps the base of the previous ring, as in calcThickness!
            clear_edge!(edge, p)
            cell = first_cell[ring, 2, p]
            while cell != 0
                i, j = window_cell(cell, centre_i, centre_j, reach)
                distance_x = top.x_origin + (i - 1) * top.cellsize - x
                distance_y = top.y_origin + (j - 1) * top.cellsize - y
                add_to_edge!(edge, p, atan(distance_y, distance_x),
                    zenith_angle(magnitude(distance_x, distance_y), base[i, j] - eye_level), 0f0)
                cell = next_cell[cell, 2, p]
            end
            interpolate_ring!(ring_values, edge, next_filled, p, 3, false)

            # mark where the canopy of this ring starts and ends; summed up below
            for a in 1:N_AZIMUTH
                top_zenith  = max(Int32(1), unsafe_trunc(Int32, round(ring_values[a, 1, p])))
                base_zenith = ring_values[a, 3, p]
                if base_zenith > top_zenith
                    from, to = top_zenith, Int32(91) - unsafe_trunc(Int32, round(91f0 - base_zenith))
                else
                    from, to = top_zenith + Int32(1), Int32(N_ZENITH)
                end
                if from <= to
                    density = ring_values[a, 2, p]
                    optical_depth[from, a, p] += density
                    optical_depth[to+1, a, p] -= density
                    thickness[from, a, p] += 1f0
                    thickness[to+1, a, p] -= 1f0
                end
            end

        end

        # sum over zenith, then convert to transmissivity
        for a in 1:N_AZIMUTH
            depth, crossed_rings = 0f0, 0f0
            for zenith in 1:N_ZENITH
                depth += optical_depth[zenith, a, p]
                crossed_rings += thickness[zenith, a, p]
                optical_depth[zenith, a, p] = exp(-0.5f0 * depth * ring_width(canopy))
                thickness[zenith, a, p] = crossed_rings * ring_width(canopy)
            end
        end

    end

end

"Azimuth bin `a + offset`, continued across +-180 deg."
@inline function wrap_azimuth(a)
    a > N_AZIMUTH && return a - N_AZIMUTH
    a < 1 && return a + N_AZIMUTH
    return a
end

"Probability that no canopy point covers the pixel at (`bin`, `position`) of azimuth bin `a`."
@inline function unpainted_by_canopy(transmissivity, overlap, reach, bin, position, a, p)
    unpainted = 1f0
    @inbounds for neighbour in 1:3
        zenith = bin - 3 + neighbour
        1 <= zenith <= N_ZENITH || continue
        for offset in 0:Int(reach[bin])
            probability = overlap[offset+1, neighbour, position, bin]
            probability > 0 || continue
            unpainted *= 1f0 - (1f0 - transmissivity[zenith, wrap_azimuth(a + offset), p]) * probability
            if 0 < offset < N_AZIMUTH ÷ 2
                unpainted *= 1f0 - (1f0 - transmissivity[zenith, wrap_azimuth(a - offset), p]) * probability
            end
        end
    end
    return unpainted
end

"Whether a canopy surface point covers the same pixel."
@inline function painted_by_surface(surface_points, cover, reach, bin, position, a, p)
    @inbounds for neighbour in 1:3
        surface_bin = bin - 2 + neighbour
        1 <= surface_bin <= N_ZENITH || continue
        for offset in 0:Int(reach[bin])
            painting = (surface_points[surface_bin, wrap_azimuth(a + offset), p] & cover[1, offset+1, neighbour, position, bin]) |
                       (surface_points[surface_bin, wrap_azimuth(a - 1 - offset), p] & cover[2, offset+1, neighbour, position, bin])
            painting != 0 && return true
        end
    end
    return false
end

# One work item per azimuth and point. `partial[:, a, p]` are the planar and hemispherical sums.
@kernel function canopy_svf_kernel!(partial, @Const(transmissivity), @Const(thickness), @Const(surface_points),
        @Const(horizon), tables, opaque_if_thick, paint_surface)

    a, p = @index(Global, NTuple)
    planar, hemi = 0f0, 0f0

    @inbounds begin

        # canopy azimuths lie at every half degree, the terrain horizon at every degree
        left, right = (a + 1) ÷ 2, a ÷ 2 + 1
        right > N_HORIZON && (right = 1)
        horizon_here = 0.5f0 * (horizon[left, p] + horizon[right, p])

        for bin in 1:N_ZENITH
            visible = visible_share(horizon_here, bin)
            (visible > 0 && a % tables.strides[bin] == 0) || continue

            sky = 0f0
            for position in 1:length(OVERLAP_POSITIONS)
                if paint_surface && painted_by_surface(surface_points, tables.surface_cover, tables.surface_reach, bin, position, a, p)
                    continue
                end
                share = unpainted_by_canopy(transmissivity, tables.canopy_overlap, tables.canopy_reach, bin, position, a, p)
                # opaque points sit exactly at whole degrees, one at each side of the bin
                nearest_degree = max(bin - 2 + position, 1)
                if opaque_if_thick && thickness[nearest_degree, a, p] > OPAQUE_THICKNESS
                    share *= max(0f0, 1f0 - OPAQUE_POINT_PIXELS / pixels_per_bin(bin))
                end
                sky += share
            end
            sky *= visible * tables.strides[bin] / length(OVERLAP_POSITIONS)
            planar += tables.weights_planar[bin] * sky
            hemi   += tables.weights_hemi[bin] * sky
        end

        partial[1, a, p] = planar
        partial[2, a, p] = hemi

    end

end

################################################################################
# Driver

# CPU threads take one point at a time; GPUs need groups that fill their SIMD lanes
workgroup_size(::KernelAbstractions.CPU) = 1
workgroup_size(::KernelAbstractions.Backend) = 64

"""
    calc_svf_direct(points, has_canopy, near_terrain, far_terrain, canopies; backend, batch_size)

Sky-view factors of `points`, a 5 x n matrix of x, y, eye level over the near terrain, eye level
over the far terrain, and ground level (all in m, x and y relative to the origin of the grids).

`canopies` is a tuple of `CanopyLayer`s with identical grids. Returns a 2 x (1 + number of
canopies) x n array: planar and hemispherical SVF, for the terrain alone and then below each
canopy. Points with `has_canopy[i] == false` get the terrain value for all canopies.
"""
function calc_svf_direct(points::AbstractMatrix{<:Real}, has_canopy::AbstractVector{Bool}, near_terrain, far_terrain,
        canopies::Tuple; backend=KernelAbstractions.CPU(), batch_size::Integer=default_batch_size(backend))

    n_points = size(points, 2)
    svf = Array{Float32}(undef, 2, 1 + length(canopies), n_points)
    n_points == 0 && return svf

    to_device(data) = Adapt.adapt(backend, data)
    group = workgroup_size(backend)
    batch_size = min(batch_size, n_points)

    weights_planar = to_device(ring_weights(:planar))
    weights_hemi   = to_device(ring_weights(:hemi))
    near_terrain, far_terrain = to_device(near_terrain), to_device(far_terrain)
    horizon     = KernelAbstractions.allocate(backend, Float32, N_HORIZON, batch_size)
    terrain_svf = KernelAbstractions.allocate(backend, Float32, 2, batch_size)

    if !isempty(canopies)
        n_rings, reach = ring_count(canopies[1]), window_reach(canopies[1])
        canopies = map(to_device, canopies)
        tables = map(to_device, canopy_tables())
        workspace = CanopyWorkspace(backend, (2reach + 1)^2, n_rings, batch_size)
        partial = KernelAbstractions.allocate(backend, Float32, 2, N_AZIMUTH, batch_size)
    end

    for first_point in 1:batch_size:n_points

        batch = first_point:min(first_point + batch_size - 1, n_points)
        n_batch = length(batch)
        batch_points = to_device(Float32.(points[:, batch]))
        batch_canopy = to_device(collect(Bool, has_canopy[batch]))

        horizon_kernel!(backend, group)(horizon, batch_points, near_terrain, far_terrain; ndrange=(N_HORIZON, n_batch))
        terrain_svf_kernel!(backend, group)(terrain_svf, horizon, weights_planar, weights_hemi; ndrange=n_batch)
        KernelAbstractions.synchronize(backend)
        svf[:, 1, batch] = Array(terrain_svf)[:, 1:n_batch]

        for (c, canopy) in enumerate(canopies)
            if any(@view has_canopy[batch])
                canopy_depth_kernel!(backend, group)(workspace, batch_points, batch_canopy, canopy, n_rings, reach; ndrange=n_batch)
                canopy_svf_kernel!(backend, group)(partial, workspace.optical_depth, workspace.thickness, workspace.surface_points,
                    horizon, tables, canopy.opaque_if_thick, canopy.paint_surface; ndrange=(N_AZIMUTH, n_batch))
                KernelAbstractions.synchronize(backend)
                canopy_svf = dropdims(sum(Array(partial), dims=2), dims=2) ./ N_AZIMUTH
            end
            for (k, point) in enumerate(batch), kind in 1:2
                svf[kind, 1+c, point] = has_canopy[point] ? canopy_svf[kind, k] : svf[kind, 1, point]
            end
        end

    end

    return svf

end

# About 1.2 MB of device memory per point with a 1 m canopy model and a 100 m radius
default_batch_size(::KernelAbstractions.CPU) = 8 * Threads.nthreads()
default_batch_size(::KernelAbstractions.Backend) = 512

################################################################################
# Connection to chm2rad! and ter2rad!

# Search distances follow rbins_hrdtm and rbins_lrdtm of the image-based method
near_terrain_layer(x, y, z, cellsize, st::SETTINGS, origin) =
    TerrainLayer(rasterise(x, y, z, cellsize, origin), Float32(2cellsize), Float32(st.highres_peri), 0f0)

function far_terrain_layer(x, y, z, cellsize, st::SETTINGS, origin)
    start_distance = st.terrain_highres ? st.highres_peri - cellsize : 1
    return TerrainLayer(rasterise(x, y, z, cellsize, origin), Float32(start_distance), Float32(st.lowres_peri), DISTANCE_GROWTH)
end

"Points in the layout that `calc_svf_direct` expects, with x and y relative to `origin`."
point_matrix(x, y, eye_near, eye_far, ground, origin) = permutedims(hcat(x .- origin[1], y .- origin[2], eye_near, eye_far, ground))

"Keyword arguments of `calc_svf_direct` from the user settings."
function svf_options(st::SETTINGS)
    backend = st.svf_backend == "cpu" ? KernelAbstractions.CPU() : st.svf_backend
    backend isa KernelAbstractions.Backend ||
        error("svf_backend must be \"cpu\" or a KernelAbstractions backend such as ROCBackend() or CUDABackend()")
    return (backend=backend, batch_size=st.svf_batch_size > 0 ? st.svf_batch_size : default_batch_size(backend))
end

"Write the result of `calc_svf_direct` to the variables that the image-based method also uses."
function write_direct_svf!(dataset, svf, canopy_names, save_terrain::Bool)
    percent(kind, layer) = round.(Int8, 100 .* svf[kind, layer, :])
    names = save_terrain ? ["terrain" => 1] : Pair{String,Int}[]
    append!(names, [name => 1 + c for (c, name) in enumerate(canopy_names)])
    for (name, layer) in names
        dataset["svf_planar_$name"][:] = percent(1, layer)
        dataset["svf_hemi_$name"][:]   = percent(2, layer)
    end
    return nothing
end
