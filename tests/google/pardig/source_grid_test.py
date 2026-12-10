import httpx
import numpy as np
import pandas as pd
import pytest
import zarr
from zarr.storage import ObjectStore

from reformatters.common.download import USER_AGENT, gcs_store
from reformatters.google.pardig.lr_analysis.template_config import (
    GooglePardigLrAnalysisTemplateConfig,
)
from reformatters.google.pardig.lr_archive import SOURCE_BUCKET, SOURCE_MAP_PREFIX
from reformatters.google.pardig.nrt_analysis.template_config import (
    GooglePardigNrtAnalysisTemplateConfig,
)
from reformatters.google.pardig.nrt_source import HISTORICAL_SOURCE_URL, SOURCE_URL
from reformatters.google.pardig.template_config import PardigMaterializedTemplateConfig


def _newest_live_source_url() -> str:
    bucket, prefix = SOURCE_URL.removeprefix("gs://").split("/", 1)
    today = pd.Timestamp.now(tz="UTC")
    with httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}) as client:
        for days_ago in range(7):
            date = today - pd.Timedelta(days=days_ago)
            day_prefix = f"{prefix}/{date:%Y%m%d}"
            response = client.get(
                f"https://storage.googleapis.com/storage/v1/b/{bucket}/o",
                params={
                    "prefix": day_prefix,
                    "matchGlob": f"{day_prefix}*/predictions.zarr/precipitation/c/0/0",
                    "fields": "items(name,size),nextPageToken",
                },
            )
            response.raise_for_status()
            listing = response.json()
            assert "nextPageToken" not in listing, f"Truncated listing for {day_prefix}"
            keys = [obj["name"] for obj in listing.get("items", []) if int(obj["size"])]
            if keys:
                return f"gs://{bucket}/{max(keys).removesuffix('/precipitation/c/0/0')}"
    pytest.fail("No PARDIG-NRT precipitation frames in the seven UTC days searched")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("source_url", "template_config"),
    [
        pytest.param(None, GooglePardigNrtAnalysisTemplateConfig(), id="nrt-live"),
        pytest.param(
            HISTORICAL_SOURCE_URL,
            GooglePardigNrtAnalysisTemplateConfig(),
            id="nrt-historical",
        ),
        pytest.param(
            f"gs://{SOURCE_BUCKET}/{SOURCE_MAP_PREFIX}",
            GooglePardigLrAnalysisTemplateConfig(),
            id="lr",
        ),
    ],
)
def test_source_grid_matches_the_published_template(
    source_url: str | None, template_config: PardigMaterializedTemplateConfig
) -> None:
    if source_url is None:
        source_url = _newest_live_source_url()
    store = ObjectStore(gcs_store(source_url), read_only=True)
    template = template_config.get_template(
        template_config.append_dim_start + template_config.append_dim_frequency
    )
    for axis in ("latitude", "longitude"):
        source = zarr.open_array(
            store,
            path=axis,
            mode="r",
            zarr_format=3,
            config={"read_missing_chunks": False},
        )
        expected = template.coords[axis].values
        assert source.shape == expected.shape, f"{source_url}: {axis} shape changed"
        assert np.allclose(source[:], expected, rtol=0, atol=6e-14), (
            f"{source_url}: {axis} values differ from the template"
        )
