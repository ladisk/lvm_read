"""
Tests for lvm_read.

They import the installed package (``pip install .``), not the file in the
repository, and can be run from any directory.
"""
import os
import pickle
import shutil
import time

import numpy as np
import pytest

import lvm_read
from lvm_read import read, read_str

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def data_file(name):
    """Path of a sample file in ``data/``."""
    return os.path.join(DATA_DIR, name)


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    """Keep the cache of every test in its own temporary directory."""
    d = tmp_path / 'cache'
    monkeypatch.setenv('LVM_READ_CACHE_DIR', str(d))
    return d


def test_short_lvm():
    data = read(data_file('short.lvm'), read_from_pickle=False)
    np.testing.assert_equal(data[0]['data'][0,0],0.914018)

    data = read(data_file('short.lvm'), read_from_pickle=True)
    np.testing.assert_equal(data[0]['data'][0, 0], 0.914018)

    data = read(data_file('short_new_line_end.lvm'), read_from_pickle=True, dump_file=False)
    np.testing.assert_equal(data[0]['data'][0, 0], 0.914018)

def test_with_empty_fields_lvm():
    data = read(data_file('with_empty_fields.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['data'][0,7],-0.011923)

def test_with_multi_time_column_lvm():
    data = read(data_file('multi_time_column.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_allclose(data[0]['data'][0],\
                               np.array([0.000000,-0.035229,0.000000,0.532608]))

def test_no_decimal_separator():
    data = read(data_file('no_decimal_separator.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['data'][0,1],-0.008807)

def test_several_comments():
    data = read(data_file('with_comments.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['data'][0,1],1.833787)

def test_comma_separator():
    data = read(data_file('comma_separator.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['data'][0,1],-0.000424)

def test_read_str_separator_from_header():
    """``read_str`` must detect the separator from the header, as ``read`` does."""
    for filename in [data_file('comma_separator.lvm'), data_file('short.lvm')]:
        with open(filename, 'r', encoding='utf8', errors='ignore') as f:
            from_str = read_str(f.read())
        from_file = read(filename, read_from_pickle=False, dump_file=False)
        np.testing.assert_equal(from_str['Segments'], from_file['Segments'])
        for s in range(from_file['Segments']):
            np.testing.assert_allclose(from_str[s]['data'], from_file[s]['data'])
            np.testing.assert_equal(from_str[s]['Channel names'],
                                    from_file[s]['Channel names'])

    with open(data_file('comma_separator.lvm'), 'r', encoding='utf8') as f:
        data = read_str(f.read())
    np.testing.assert_equal(data[0]['data'][0,1], -0.000424)

def test_wrong_separator_raises():
    """A wrong separator must raise a meaningful error, not `KeyError: -1`."""
    with open(data_file('comma_separator.lvm'), 'r', encoding='utf8') as f:
        content = f.read()
    with pytest.raises(ValueError, match='separator'):
        read_str(content, separator='\t')
    with pytest.raises(ValueError, match='separator'):
        read_str('not an lvm file at all')

def test_missing_x_columns():
    """A header without X_Columns must not raise; the X column is assumed present."""
    with open(data_file('short.lvm'), 'r', encoding='utf8', errors='ignore') as f:
        content = f.read()
    reference = read_str(content)
    stripped = '\n'.join(l for l in content.splitlines()
                         if not l.startswith('X_Columns'))
    data = read_str(stripped)
    # the first column is now the (empty) X column, the channels follow
    np.testing.assert_equal(data[0]['Channel names'][0], 'X_Value')
    np.testing.assert_equal(np.all(np.isnan(data[0]['data'][:, 0])), True)
    np.testing.assert_allclose(data[0]['data'][:, 1:], reference[0]['data'])

def test_header_values_are_not_executed():
    """Header values must be parsed as literals, never executed as Python code."""
    with open(data_file('short.lvm'), 'r', encoding='utf8', errors='ignore') as f:
        content = f.read()

    reference = read_str(content)
    np.testing.assert_equal(reference[0]['Channels'], 2)
    np.testing.assert_equal(reference[0]['Samples'][0], 10)
    np.testing.assert_allclose(reference[0]['Delta_X'][0], 3.90625e-05)

    for original, payload in [('Channels\t2', "Channels\t__import__('os').getpid()"),
                              ('Delta_X\t3,906250E-5', "Delta_X\t__import__('os').getpid()")]:
        assert original in content
        with pytest.raises(ValueError):
            read_str(content.replace(original, payload))

def test_comments_on_some_rows():
    """A row carrying a comment has one field more than the rest (PR #18)."""
    data = read(data_file('comments_on_some_rows.lvm'), read_from_pickle=False, dump_file=False)
    values = data[0]['data']
    reference = read(data_file('short.lvm'), read_from_pickle=False, dump_file=False)[0]['data']

    # same measurement as short.lvm, with a comment added to two of the ten rows
    np.testing.assert_equal(values.ndim, 2)
    np.testing.assert_equal(values.shape, (10, 3))
    np.testing.assert_allclose(values[:, :2], reference)
    np.testing.assert_equal(np.all(np.isnan(values[:, 2])), True)
    # the block must stay numeric, so that it can be used as an array
    np.testing.assert_equal(values.dtype, np.dtype('float64'))
    np.testing.assert_allclose(values[0, 0], 0.914018)

def test_uneven_comments():
    """Comments are kept as text; rows without one are shorter (issue #12)."""
    data = read(data_file('uneven_comments.lvm'), read_from_pickle=False, dump_file=False)
    values = data[0]['data']

    # X_Value + 29 channels + the comment column, which never holds a number
    np.testing.assert_equal(values.dtype, np.dtype('float64'))
    np.testing.assert_equal(values.shape, (16, 31))
    np.testing.assert_equal(np.all(np.isnan(values[:, -1])), True)
    np.testing.assert_allclose(values[0, :3], [0.0, 447.224647, 2300.783165])
    np.testing.assert_allclose(values[0, 25:30],
                               [6.308925, 5.033220, 16.512546, 1.317933, 2.589110])
    # a row that stops after the 24th channel is padded, not dropped
    np.testing.assert_allclose(values[-1, 24], -242.027870)
    np.testing.assert_equal(np.all(np.isnan(values[-1, 25:])), True)

    np.testing.assert_equal(data[0]['comments'],
                            ['DummyComment', '', '', '',
                             'DummyComment', '', '', '',
                             'DummyComment', '', '', '',
                             'DummyComment', '', '', ''])

def test_comments_are_read_as_text():
    """The text of a comment used to be lost as nan in the data block."""
    data = read(data_file('with_comments.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['comments'][0], 'LOST COMMUNICATION')
    np.testing.assert_equal(data[0]['comments'][1], 'OK')

    data = read(data_file('comments_on_some_rows.lvm'), read_from_pickle=False, dump_file=False)
    np.testing.assert_equal(data[0]['comments'][2], 'hammer impact')
    np.testing.assert_equal(data[0]['comments'][0], '')

    # a segment without a Comment channel gets no comments at all
    data = read(data_file('with_empty_fields.lvm'), read_from_pickle=False, dump_file=False)
    assert 'comments' not in data[0]

if __name__ == '__mains__':
    np.testing.run_module_suite()

if __name__ == '__main__':
    test_comma_separator()
    #timing_on_long_short_lvm()

def _malicious_pickle(pkl, marker):
    """Write a pickle that creates ``marker`` when it is loaded."""
    class Gadget:
        def __reduce__(self):
            return (_touch, (str(marker),))
    with open(pkl, 'wb') as f:
        pickle.dump(Gadget(), f)


def _touch(p):
    open(p, 'w').close()
    return {'Segments': 0, 'pwned': True}


@pytest.mark.parametrize('kwargs', [{}, {'read_from_pickle': False},
                                    {'read_from_pickle': True, 'dump_file': False}])
def test_sidecar_pickle_is_never_loaded(tmp_path, kwargs):
    """A ``.lvm.pkl`` that came with the data must not be unpickled (issue #26)."""
    lvm = tmp_path / 'run1.lvm'
    shutil.copy(data_file('short.lvm'), lvm)
    marker = tmp_path / 'loaded'
    _malicious_pickle(str(lvm) + '.pkl', marker)
    os.utime(str(lvm) + '.pkl', (time.time() + 10, time.time() + 10))

    data = read(str(lvm), **kwargs)

    assert not marker.exists()
    assert 'pwned' not in data
    np.testing.assert_equal(data[0]['data'][0, 0], 0.914018)


def test_no_file_without_lvm(tmp_path):
    """Only a ``.pkl`` without the ``.lvm`` is no longer read."""
    _malicious_pickle(str(tmp_path / 'x.lvm.pkl'), tmp_path / 'loaded')
    with pytest.raises(FileNotFoundError):
        read(str(tmp_path / 'x.lvm'))
    assert not (tmp_path / 'loaded').exists()


def test_cache_in_user_dir(tmp_path, cache_dir):
    """The cache goes to the cache directory, keyed by contents, not next to the file."""
    lvm = tmp_path / 'a.lvm'
    shutil.copy(data_file('short.lvm'), lvm)
    first = read(str(lvm))
    assert not os.path.exists(str(lvm) + '.pkl')
    cached = list(cache_dir.glob('*.pkl'))
    assert len(cached) == 1

    # a copy with the same contents under another name uses the same cache
    other = tmp_path / 'b.lvm'
    shutil.copy(lvm, other)
    again = read(str(other))
    assert list(cache_dir.glob('*.pkl')) == cached
    np.testing.assert_equal(again[0]['data'], first[0]['data'])

    # changed contents get a new cache entry and are parsed again
    with open(other, 'a') as f:
        f.write('\n')
    read(str(other))
    assert len(list(cache_dir.glob('*.pkl'))) == 2


def test_cache_is_used(tmp_path, cache_dir):
    lvm = tmp_path / 'a.lvm'
    shutil.copy(data_file('short.lvm'), lvm)
    read(str(lvm))
    cache_file = lvm_read._cache_file(str(lvm))
    with open(cache_file, 'wb') as f:
        pickle.dump({'Segments': 0, 'from_cache': True}, f)
    assert read(str(lvm))['from_cache']
    assert 'from_cache' not in read(str(lvm), read_from_pickle=False)


def test_unwritable_cache_dir(tmp_path, monkeypatch):
    """A cache that cannot be written does not stop the file being read."""
    blocker = tmp_path / 'file'
    blocker.write_text('')
    monkeypatch.setenv('LVM_READ_CACHE_DIR', str(blocker / 'cache'))
    data = read(data_file('short.lvm'))
    np.testing.assert_equal(data[0]['data'][0, 0], 0.914018)


def test_corrupt_cache_is_ignored(tmp_path, cache_dir):
    lvm = tmp_path / 'a.lvm'
    shutil.copy(data_file('short.lvm'), lvm)
    cache_file = lvm_read._cache_file(str(lvm))
    os.makedirs(os.path.dirname(cache_file))
    with open(cache_file, 'wb') as f:
        f.write(b'not a pickle')
    data = read(str(lvm))
    np.testing.assert_equal(data[0]['data'][0, 0], 0.914018)
