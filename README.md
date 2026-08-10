# Ray tracer

An idiomatic, typed Python implementation of [*Ray Tracing in One Weekend*][book],
with some ideas borrowed from Sebastian Lague's [*Coding Adventure: Ray
Tracing*][video].

## Run it

This project uses [uv](https://docs.astral.sh/uv/):

```console
uv sync
uv run ray-tracer
```

This creates `image.png` at 400×225 pixels. The output extension selects either
the Pillow PNG encoder or the plain-text PPM encoder:

```console
uv run ray-tracer --output wide.png --width 800 --aspect-ratio 16:9
uv run ray-tracer --output exact.ppm --width 800 --height 600
uv run ray-tracer --output portrait.png --height 600 --aspect-ratio 3:4
```

Any two of `--width`, `--height`, and `--aspect-ratio` determine the image;
supplying all three is rejected as over-specified. Missing values fall back to
a width of 400 and a 16:9 ratio. Aspect ratios accept colon notation such as
`16:9` or a decimal such as `1.7778`. Use `--quiet` to hide the tqdm progress
bar. Rendering uses 10 samples per pixel by default:

```console
uv run ray-tracer --samples-per-pixel 100
uv run ray-tracer --samples-per-pixel 1  # Original point sampling
uv run ray-tracer --samples-per-pixel 100 --max-depth 50 --seed 42
```

Multiple samples use uniform stochastic supersampling over each pixel. Their
colors are averaged with a box filter to soften aliased edges. Pass `--seed`
to reproduce the same random samples in later renders. `--max-depth` limits
recursive bounces, while near-zero intersections are ignored to prevent shadow
acne.

## Materials

Each sphere owns a material, which decides both the direction a bounce
continues in and the fraction of each color channel that survives it.
`Material.scatter` returns `None` to absorb the ray, ending the path.

- `LambertianDiffuse` scatters with cosine-weighted probability;
- `UniformDiffuse` scatters uniformly over the outward hemisphere;
- `Glossy` interpolates between the matte and mirror directions by a
  `smoothness` in `[0, 1]`, an artistic control rather than a physical one; at
  1 it is a perfect mirror;
- `Dielectric` refracts through clear surfaces such as glass, reflecting
  instead past the critical angle or when the Schlick term wins.

Because every sphere carries its own material, a scene can mix them freely.
The default scene in `_get_world` lays out three rows: mattes, a coated red,
and metals at the back, four refractive indices in the middle, and a `Glossy`
smoothness ramp in front. Edit it there to experiment rather than reaching for
a command-line flag.

Most engines call the smoothness control **roughness** and run it the other
way, so `smoothness` is `1 - roughness`. Unity uses smoothness, while Unreal,
glTF, and Blender use roughness. Neither is a microfacet model: a physically
based one would sample a normal distribution such as GGX and weight it by
Fresnel and shadowing terms, rather than interpolating two directions.

### Tinted and untinted highlights

A real tomato is red, but its highlights are white. Light reaching the pigment
comes back red, while light bouncing off the fruit's clear waxy skin never
enters the pigment at all and keeps the colour of the lamp. Metals have no such
coating, so they really do tint what they reflect. This distinction is the
[video][video]'s, and it is the same one modern engines expose as *metallic*.

`Glossy` splits the two with `specular_probability`, the chance a bounce
reflects off the coating rather than penetrating it, and `specular_color`, the
tint of those reflections. The defaults describe a metal — reflect every time,
tinted by the albedo:

```python
copper = Glossy(Color(0.85, 0.45, 0.25), smoothness=0.8)

tomato = Glossy(
    Color(0.75, 0.12, 0.15),
    smoothness=0.94,
    specular_probability=0.14,
    specular_color=Color(1.0, 1.0, 1.0),
)
```

Without this, every shiny surface reads as metal, however unmetallic its
colour.

`Dielectric.refraction_index` is measured **relative to whatever encloses the
surface**, not to a vacuum. Glass sitting in air is `1.5`; a bubble of air
inside that glass is `1.0 / 1.5`. The renderer tracks no medium stack, so
nesting has to be spelled out this way by whoever builds the scene. That makes
a hollow sphere two objects: a glass sphere, and a slightly smaller air sphere
sharing its centre, leaving a thin glass shell between them.

## Camera

`View` holds where the camera sits (`look_from`), what it aims at (`look_at`),
which way is vertical (`world_up`), and the full top-to-bottom opening angle
(`vertical_fov`). The horizontal angle follows from the aspect ratio as
`2 · atan(aspect · tan(vertical_fov / 2))` — the tangent scales, not the angle.

`lens_radius` opens the lens from a pinhole into a disk, which blurs everything
away from the focus plane. `focus_distance` places that plane, and defaults to
whatever `look_at` is aimed at. The book parameterises the lens as a
`defocus_angle` instead, which is the angle the same disk subtends from the
focus plane — `lens_radius = focus_distance · tan(defocus_angle / 2)`. A radius
is what PBRT, Arnold, and Blender expose, and unlike the angle it does not
resize the lens when the camera is refocused.

The viewport sits **on** the focus plane rather than at some fixed distance.
That is what makes the plane sharp: every ray for a pixel starts somewhere
different on the lens but aims at the same viewport point, so they all meet
there and diverge either side of it. Because the viewport is also scaled by
that distance, moving it changes nothing about a pinhole render — the distance
only becomes meaningful once the lens has width.

The scene's camera lives in `_get_view`, alongside `_get_world`. Pass
`--pinhole` to close the lens completely, which turns depth of field off and
brings every row into focus at once:

```console
uv run ray-tracer --pinhole  # Sharp everywhere, for comparing materials
```

## Color encoding

Rendering happens in linear light, where a value is proportional to energy so
that averaging samples and attenuating bounces stay physically meaningful. Image
viewers instead assume sRGB-encoded bytes and apply a decoding curve of roughly
`x ** 2.2` before emitting light, so writing linear values straight to disk
displays them far too dark — a linear 0.5 emits about 22% of full brightness
rather than 50%. Output therefore pre-applies the inverse curve, which the
display's own curve then cancels. [This video][gamma-video] walks through it
visually.

```console
uv run ray-tracer --color-encoding srgb       # Default; the piecewise standard
uv run ray-tracer --color-encoding gamma-2.2  # Pure power curve
uv run ray-tracer --color-encoding gamma-2    # The book's square-root approximation
uv run ray-tracer --color-encoding linear     # Uncorrected, for comparison
```

The encoding is applied once, to the averaged color, immediately before
quantizing to bytes. Encoding each sample instead would average a concave curve
and bias every supersampled pixel dark.

## Development

```console
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

The implementation deliberately adapts the C++ design to Python:

- immutable data classes represent vectors and rays;
- arithmetic operators make the geometry read like its equations;
- `Shape.intersect` returns `Intersection | None` instead of mutating an output
  parameter;
- `Intersection.from_outward_normal` constructs a complete, valid result and
  orients its normal against the incoming ray;
- the abstract `Shape` base class leaves room for later geometry types;
- `Material.scatter` returns a `Scatter | None` rather than filling two output
  parameters and returning a bool, mirroring `Shape.intersect`;
- a world is an ordinary sequence of shapes, with the rendering pipeline
  selecting the nearest intersection;
- rendering produces a format-independent `FrameBuffer`, which can be encoded
  as PPM or PNG without coupling file formats to camera geometry;
- a frozen `RenderSettings` groups the sampling, tracing, and encoding options
  into one validated value instead of threading each through every call;
- `constants.py` holds only the values that couple two or more modules, so a
  change to one cannot silently drift from the other;
- a frozen `View` carries where the camera sits, what it aims at, how wide it
  sees, and how far its lens opens, leaving `Camera` to hold only image
  dimensions and the projection derived from the two;
- `Camera` owns projection geometry and primary-ray construction, while the
  rendering module owns image iteration, progress, coloring, and framebuffer
  construction.

[book]: https://raytracing.github.io/books/RayTracingInOneWeekend.html#surfacenormalsandmultipleobjects/frontfacesversusbackfaces
[video]: https://www.youtube.com/watch?v=Qz0KTGYJtUk
[gamma-video]: https://www.youtube.com/watch?v=wFx0d9c8WMs
