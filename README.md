# swot_miz_eddy

Model, dataset, tools and scripts for the automated detection and analysis of ocean eddies in the
marginal ice zone (MIZ) from SWOT Level-2 KaRIn L2_LR_SSH (version D) data.

The code, models, and datasets are currently being organized and uploaded. Early version can be requested via email.

## Installation

**Python ≥ 3.10** is required. Create the environment and install this package into it with pip. Conda is recommended (for gdal installation).

```bash
git clone https://github.com/Galasnow/swot_miz_eddy.git
cd swot_miz_eddy

# 1. environment with GDAL (python 3.12; any version >= 3.10)
conda create -n swot-miz-eddy python=3.12
conda activate swot-miz-eddy
conda install gdal

# 2. this package: editable for development, plain install otherwise
pip install -e .
# or: uv pip install -e .
```

Check that the package resolves:

```bash
python -c "import swot_miz_eddy; print(swot_miz_eddy.__version__)"
# 0.1.0
```

## Configuration

- **Paths** — no setup is needed for a fresh clone: `swot_miz_eddy/configs/paths.default.yaml`
  (shipped in the wheel) points every directory at the repository `data/` tree with relative paths:
To override on your machine — for example keep the `.nc`/`.npz`/`.tif` on another drive while
writing analysis results into the repository — copy the template to `configs/paths.yaml` and edit it:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

`configs/paths.yaml` is machine-specific and **not committed**. It replaces the built-in default
as a whole (write every key); absolute and relative paths can be mixed, e.g.
`unsmoothed_nc_dir: 'F:\eddy\unsmoothed'` with `results_dir: data/results`.

Relative paths are resolved against, in order: `SWOTMIZ_ROOT` → the source checkout root
(directory containing `pyproject.toml`) → current working directory. Absolute paths are used as-is.
