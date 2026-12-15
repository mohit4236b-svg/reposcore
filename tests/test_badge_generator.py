"""Tests for badge_generator."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from badge_generator import generate_shields_io_badge_url


def test_shields_badge_uses_rounded_score_for_color():
    assert generate_shields_io_badge_url(89.5) == (
        "https://img.shields.io/static/v1?label=reposcore&message=90/100&color=brightgreen"
    )
    assert generate_shields_io_badge_url(89.4) == (
        "https://img.shields.io/static/v1?label=reposcore&message=89/100&color=green"
    )


def test_shields_badge_ml_score_73():
    assert generate_shields_io_badge_url(73.0) == (
        "https://img.shields.io/static/v1?label=reposcore&message=73/100&color=yellowgreen"
    )
