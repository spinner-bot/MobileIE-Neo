"""Reuse the established fixed continuous training sampler unchanged."""
import sys
from tf_io import ROOT
sys.path.insert(0,str(ROOT/'research/8.video-backbone/native-temporal-stem'))
from data import Pool8
