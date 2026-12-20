
"""Tests for external dataset annotation conversion."""

import numpy as np
import pytest

from src.run_external_evaluation import xml_to_mask


def test_polygon_conversion(tmp_path):
    """Verify exact rasterization of a square nucleus."""

    path = tmp_path / "sample.xml"

    path.write_text("""
    <Annotations>
      <Annotation>
        <Regions>
          <Region NegativeROA="0">
            <Vertices>
              <Vertex X="2" Y="2"/>
              <Vertex X="5" Y="2"/>
              <Vertex X="5" Y="5"/>
              <Vertex X="2" Y="5"/>
            </Vertices>
          </Region>
        </Regions>
      </Annotation>
    </Annotations>
    """)

    mask, count = xml_to_mask(path, (10, 10))

    expected = np.zeros((10, 10), dtype=bool)
    expected[2:6, 2:6] = True

    assert count == 1
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, expected)


def test_multiple_nuclei(tmp_path):
    """Verify multiple polygons and coordinate orientation."""

    path = tmp_path / "multiple.xml"

    path.write_text("""
    <Annotations>
      <Annotation>
        <Regions>
          <Region NegativeROA="0">
            <Vertices>
              <Vertex X="1" Y="2"/>
              <Vertex X="3" Y="2"/>
              <Vertex X="3" Y="4"/>
              <Vertex X="1" Y="4"/>
            </Vertices>
          </Region>
          <Region NegativeROA="0">
            <Vertices>
              <Vertex X="6" Y="7"/>
              <Vertex X="8" Y="7"/>
              <Vertex X="8" Y="9"/>
              <Vertex X="6" Y="9"/>
            </Vertices>
          </Region>
        </Regions>
      </Annotation>
    </Annotations>
    """)

    mask, count = xml_to_mask(path, (12, 12))

    expected = np.zeros((12, 12), dtype=bool)
    expected[2:5, 1:4] = True
    expected[7:10, 6:9] = True

    assert count == 2
    np.testing.assert_array_equal(mask, expected)


def test_invalid_polygon(tmp_path):
    """Reject polygons containing fewer than three vertices."""

    path = tmp_path / "invalid.xml"

    path.write_text("""
    <Annotations>
      <Annotation>
        <Regions>
          <Region NegativeROA="0">
            <Vertices>
              <Vertex X="1" Y="1"/>
              <Vertex X="2" Y="2"/>
            </Vertices>
          </Region>
        </Regions>
      </Annotation>
    </Annotations>
    """)

    with pytest.raises(ValueError):
        xml_to_mask(path, (10, 10))


def test_negative_region(tmp_path):
    """Reject unsupported negative annotation regions."""

    path = tmp_path / "negative.xml"

    path.write_text("""
    <Annotations>
      <Annotation>
        <Regions>
          <Region NegativeROA="1"/>
        </Regions>
      </Annotation>
    </Annotations>
    """)

    with pytest.raises(ValueError):
        xml_to_mask(path, (10, 10))
