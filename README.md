# Ray tracer

An idiomatic, typed Python implementation of [*Ray Tracing in One Weekend*][book].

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
- `Metal` mirrors the incoming ray, blurred by a `fuzz` radius in `[0, 1]`.

Because every sphere carries its own material, a scene can mix all three
freely. The default scene in `_get_world` places a matte ground and centre
sphere between two metal spheres at fuzz 0.3 and 1.0; edit it there to
experiment rather than reaching for a command-line flag.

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
- `Camera` owns projection geometry and primary-ray construction, while the
  rendering module owns image iteration, progress, coloring, and framebuffer
  construction.

[book]: https://raytracing.github.io/books/RayTracingInOneWeekend.html#surfacenormalsandmultipleobjects/frontfacesversusbackfaces
[gamma-video]: https://www.youtube.com/watch?v=wFx0d9c8WMs
