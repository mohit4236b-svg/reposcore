"""Tests for badge_generator."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from badge_generator import generate_shields_io_badge_url


def test_shields_badge_uses_rounded_score_for_color():
    assert generate_shields_io_badge_url(89.5) == (
        "https://img.shields.io/badge/reposcore-90%25-brightgreen.svg"
    )
    assert generate_shields_io_badge_url(89.4) == (
        "https://img.shields.io/badge/reposcore-89%25-green.svg"
    )


def test_shields_badge_ml_score_73():
    assert generate_shields_io_badge_url(73.0) == (
        "https://img.shields.io/badge/reposcore-73%25-yellowgreen.svg"
    )
