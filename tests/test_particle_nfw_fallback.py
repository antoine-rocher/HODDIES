"""Particle sampling retains host phase space for satellites needing NFW fallback."""
import importlib

import numba
import numpy as np
import pytest

from HODDIES.sim_loader.abacus_io import AbacusSummitSim
from HODDIES.sim_loader.sim_loader import Base_catalogue
from test_central_velocity_bias import make_hod

hod_module = importlib.import_module('HODDIES.hod')


def exercise(kind, availability, integers, factor, monkeypatch, vel_sat='rd_normal'):
    numba.set_num_threads(2)
    hod = make_hod(satellites=True, size=4, LRG=dict(f_sigv=factor, f_vcen=.3,
                    vel_sat=vel_sat, exp_frac=0., nfw_rescale=1.))
    hod.boxsize = 1000.
    dtype = np.int64 if integers else np.float64
    positions = np.array([[0., 0., 0.], [50., 80., 100.],
                          [200., 350., 500.], [700., 750., 800.]], dtype=dtype)
    velocities = np.array([[100., -40., 9.], [700., 80., 2.],
                           [-50., 30., 5.], [70., -11., 20.]], dtype=dtype)
    for j, axis in enumerate('xyz'):
        hod.hcat[axis] = positions[:, j]
        hod.hcat['v'+axis] = velocities[:, j]
    hod.hcat['halo_id'] = np.array([30, 10, 20, 40])
    original = hod.hcat.deepcopy()
    counts = np.array([3, 0, 3, 2])
    available = {'mixed': [3, 1, 2, 0], 'none': [0, 1, 0, 0],
                 'all': [3, 1, 3, 2]}[availability]
    particle_pos, particle_vel, particle_id = [], [], []
    for i, n in enumerate(available):
        for j in range(n):
            # Include a genuine particle exactly at the origin; it must survive.
            particle_pos.append(positions[i] + j*np.array([.025, .05, .075]))
            particle_vel.append(velocities[i] + (j+.5)*np.array([.5, -.75, 1.25]))
            particle_id.append(original['halo_id'][i])
    particle_pos = np.asarray(particle_pos)
    particle_vel = np.asarray(particle_vel)
    cls = AbacusSummitSim if kind == 'abacus' else Base_catalogue
    loader = cls.__new__(cls)
    loader.hcat, loader.nthreads, loader.logger = hod.hcat, 2, hod.logger
    if kind == 'abacus':
        loader.part_subsamples = dict(pos=particle_pos, vel=particle_vel)
        hod.hcat['npoutA'] = np.array(available)
        hod.hcat['npstartA'] = np.r_[0, np.cumsum(available)[:-1]]
    else:
        loader.part_subsamples = dict(halo_id=np.array(particle_id))
        for j, axis in enumerate('xyz'):
            loader.part_subsamples[axis] = particle_pos[:, j]
            loader.part_subsamples['v'+axis] = particle_vel[:, j]
    hod.base_catalog = loader
    hod.part_subsamples = loader.part_subsamples
    hod.args['use_particles'] = True
    source = hod.hcat.deepcopy()
    monkeypatch.setattr(hod_module, 'compute_N', lambda *a, **k:
                        (np.ones(4, dtype=bool), counts.copy(), int(counts.sum())))
    captured = {}
    assign = loader.assign_sat_to_part

    def sample(*args, **kwargs):
        result = assign(*args, **kwargs)
        if kind == 'generic':
            # Missing payload is undefined in this API: poison it deterministically.
            for values in result[:6]:
                values[result[-1]] = np.nan
        captured['particle'] = tuple(values.copy() for values in result)
        return result

    monkeypatch.setattr(loader, 'assign_sat_to_part', sample)
    real_nfw = hod_module.compute_fast_NFW

    def nfw(*args, **kwargs):
        captured['host_phase_space'] = tuple(values.copy() for values in args[:6])
        return real_nfw(*args, **kwargs)

    monkeypatch.setattr(hod_module, 'compute_fast_NFW', nfw)
    result = hod.make_mock_cat(fix_seed=42, verbose=False)
    satellites = result[result['Central'] == 0]
    missing = captured['particle'][-1]
    np.testing.assert_array_equal(satellites['halo_id'], np.repeat(source['halo_id'], counts))
    columns = ('x', 'y', 'z', 'vx', 'vy', 'vz')
    if missing.any():
        for column, actual in zip(columns, captured['host_phase_space']):
            np.testing.assert_array_equal(actual, np.repeat(source[column], counts)[missing],
                                          err_msg='NFW must receive true host '+column)
        delta = np.column_stack([satellites[axis][missing] - np.repeat(source[axis], counts)[missing]
                                  for axis in 'xyz'])
        radius = np.linalg.norm(delta, axis=1)
        assert np.all(radius > 0.)
        assert np.all(radius <= np.repeat(source['Rh'], counts)[missing]/1000.+1.e-6)
        if factor == 0.:
            for axis in 'xyz':
                np.testing.assert_array_equal(satellites['v'+axis][missing],
                    np.repeat(source['v'+axis], counts)[missing])
    else:
        assert 'host_phase_space' not in captured
    valid = ~missing
    for column, sampled in zip(columns, captured['particle'][:6]):
        np.testing.assert_array_equal(satellites[column][valid], sampled[valid])
    if valid.any() and availability != 'none':
        assert np.any(np.all(np.column_stack([satellites[a][valid] for a in 'xyz']) == 0., axis=1))
    if integers and valid.any():
        assert np.any(satellites['x'][valid] != np.floor(satellites['x'][valid]))
    for column in source.columns():
        np.testing.assert_array_equal(hod.hcat[column], source[column])


@pytest.mark.parametrize('kind', ['abacus', 'generic'])
@pytest.mark.parametrize('availability', ['mixed', 'none', 'all'])
@pytest.mark.parametrize('integers', [False, True])
@pytest.mark.parametrize('factor', [0., .5])
def test_particle_fallback_keeps_host_frame(kind, availability, integers, factor, monkeypatch):
    exercise(kind, availability, integers, factor, monkeypatch)


@pytest.mark.parametrize('kind', ['abacus', 'generic'])
def test_nfw_velocity_mode_uses_same_host_frame(kind, monkeypatch):
    exercise(kind, 'mixed', False, 0., monkeypatch, vel_sat='NFW')
