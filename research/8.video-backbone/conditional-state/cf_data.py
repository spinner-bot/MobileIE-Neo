"""Reuse the original continuous T8 owned training sampler without changing it."""
import sys
from cf_io import ROOT
sys.path.insert(0,str(ROOT/'research/8.video-backbone/native-temporal-stem'))
from data import Pool8
