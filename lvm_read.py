"""
This module is used for the reading LabView Measurement File

Author: Janko Slavič et al. (janko.slavic@fs.uni-lj.si)
"""
from ast import literal_eval
import hashlib
import os
from os import path
import pickle
import sys
import tempfile
import numpy as np
import io

__version__ = '1.26'

def _cache_dir():
    """Directory of the parsed-file cache, private to the current user.

    ``LVM_READ_CACHE_DIR`` overrides the default, which is the platform's
    per-user cache directory.
    """
    custom = os.environ.get('LVM_READ_CACHE_DIR')
    if custom:
        return custom
    if sys.platform == 'win32':
        base = os.environ.get('LOCALAPPDATA') or path.expanduser(r'~\AppData\Local')
    elif sys.platform == 'darwin':
        base = path.expanduser('~/Library/Caches')
    else:
        base = os.environ.get('XDG_CACHE_HOME') or path.expanduser('~/.cache')
    return path.join(base, 'lvm_read')


def _cache_file(filename):
    """Cache file for ``filename``, named by a hash of its contents.

    The name also holds the package version, so a new release does not read
    a cache written by an older one.
    """
    h = hashlib.sha256()
    with open(filename, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return path.join(_cache_dir(), '{}-{}.pkl'.format(h.hexdigest(), __version__))


def _lvm_pickle(cache_file):
    """Read parsed lvm data from the user's cache.

    Only the cache that ``_lvm_dump`` wrote is read, never a file that sits
    next to the data: a pickle can run code when it is loaded.

    :param cache_file: path from ``_cache_file``
    :return lvm_data: dict with lvm data, or False if there is no usable cache
    """
    try:
        with open(cache_file, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return False


def _lvm_dump(lvm_data, cache_file, protocol=-1):
    """Write parsed lvm data to the user's cache.

    A cache that cannot be written (for example a read-only home directory)
    is skipped silently.

    :param lvm_data: lvm data dict
    :param cache_file: path from ``_cache_file``
    :param protocol: pickle protocol
    """
    directory = path.dirname(cache_file)
    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as f:
                pickle.dump(lvm_data, f, protocol=protocol)
            os.replace(tmp, cache_file)
        except BaseException:
            os.unlink(tmp)
            raise
    except OSError:
        pass

def _get_separator(file):
    separator = '\t'
    i = 0
    for line in file:
        if line.startswith('Separator'):
            separator = line.strip()[9]
            break
        if i>20: 
            break
        i+=1
        
    if isinstance(file, io.IOBase):
        file.seek(0) 
    return separator

def _read_lvm_base(filename):
    """ Base lvm reader. Should be called from ``read``, only

    :param filename: filename of the lvm file
    :return lvm_data: lvm dict
    """
    with open(filename, 'r', encoding="utf8", errors='ignore') as f:
        separator = _get_separator(f)
        lvm_data = read_lines(f, separator=separator)
    return lvm_data


def read_lines(lines, separator='\t'):
    """ Read lines of strings.

    :param lines: lines of the lvm file
    :param separator: column separator used in the lvm file
    :return lvm_data: lvm dict; a segment whose last channel is ``Comment``
                      also holds ``comments``, one string per row ('' where
                      the row carries none)
    :raises ValueError: if no data segment is found (usually a wrong separator)
    """
    lvm_data = dict()
    lvm_data['Decimal_Separator'] = '.'
    data_channels_comment_reading = False
    data_reading = False
    segment = None
    seg_data = []
    seg_comments = None
    comment_column = None
    first_column = 0
    nr_of_columns = 0
    segment_nr = 0
    def to_float(a):
        try:
            return float(a.replace(lvm_data['Decimal_Separator'], '.'))
        except:
            return np.nan
    for line in lines:
        line = line.replace('\r', '')
        line_sp = line.replace('\n', '').split(separator)
        if line_sp[0] in ['***End_of_Header***', 'LabVIEW Measurement']:
            continue
        elif line in ['\n', separator+'\n']:
            # segment finished, new segment follows
            segment = dict()
            lvm_data[segment_nr] = segment
            data_reading = False
            segment_nr += 1
            continue
        elif data_reading:  # this was moved up, to speed up the reading
            seg_data.append([to_float(a) for a in
                             line_sp[first_column:(nr_of_columns + 1)]])
            if comment_column is not None:
                # the comment is text, so it ends up as nan in ``data``; keep it
                seg_comments.append(line_sp[comment_column]
                                    if len(line_sp) > comment_column else '')
        elif segment == None:
            if len(line_sp) == 2:
                key, value = line_sp
                lvm_data[key] = value
        elif segment != None:
            if line_sp[0] == 'Channels':
                key, value = line_sp[:2]
                nr_of_columns = len(line_sp) - 1
                segment[key] = literal_eval(value)
                if nr_of_columns < segment['Channels']:
                    nr_of_columns = segment['Channels']
                data_channels_comment_reading = True
            elif line_sp[0] == 'X_Value':
                seg_data = []
                segment['data'] = seg_data
                # if the header does not state X_Columns, assume the X column
                # is present: an extra all-nan column is obvious to spot,
                # while dropping a real channel would pass unnoticed
                if lvm_data.get('X_Columns', 'One') == 'No':
                    first_column = 1
                segment['Channel names'] = line_sp[first_column:(nr_of_columns + 1)]
                if segment['Channel names'][-1:] == ['Comment']:
                    comment_column = first_column + len(segment['Channel names']) - 1
                    seg_comments = []
                    segment['comments'] = seg_comments
                else:
                    comment_column = None
                data_channels_comment_reading = False
                data_reading = True
            elif data_channels_comment_reading:
                key, values = line_sp[0], line_sp[1:(nr_of_columns + 1)]
                if key in ['Delta_X', 'X0', 'Samples']:
                    segment[key] = [literal_eval(val.replace(lvm_data['Decimal_Separator'], '.'))
                                    if val else np.nan for val in values]
                else:
                    segment[key] = values
            elif len(line_sp) == 2:
                key, value = line_sp
                segment[key] = value

    if segment_nr and not lvm_data[segment_nr - 1]:
        # the data ended with an empty line, which opened an empty segment
        del lvm_data[segment_nr - 1]
        segment_nr -= 1
    if segment_nr == 0:
        raise ValueError('no data segment found; the separator {!r} does not '
                         'match the file. If the header has no `Separator` '
                         'field, pass the separator explicitly.'.format(separator))
    lvm_data['Segments'] = segment_nr
    for s in range(segment_nr):
        rows = lvm_data[s]['data']
        try:
            lvm_data[s]['data'] = np.asarray(rows, dtype=float)
        except ValueError:
            # a row carrying a comment has one field more than the rest, so
            # the block is ragged; pad the shorter rows to the full width
            width = max(map(len, rows), default=0)
            lvm_data[s]['data'] = np.asarray(
                [row + [np.nan] * (width - len(row)) for row in rows], dtype=float)
    return lvm_data


def read_str(str, separator=None):
    """
    Parse the string as the content of lvm file.

    :param str:       input string
    :param separator: column separator; if ``None`` (default), it is read from
                      the ``Separator`` field in the header (``\\t`` if absent)
    :return:          dictionary with lvm data

    Examples
    --------
    >>> import numpy as np
    >>> import urllib
    >>> filename = 'short.lvm' #download a sample file from github
    >>> sample_file = urllib.request.urlopen('https://github.com/ladisk/lvm_read/blob/master/data/'+filename).read()
    >>> str = sample_file.decode('utf-8') # convert to string
    >>> lvm = lvm_read.read_str(str) #read the string as lvm file content
    >>> lvm.keys() #explore the dictionary
    dict_keys(['', 'Date', 'X_Columns', 'Time_Pref', 'Time', 'Writer_Version',...
    """
    lines = str.splitlines(keepends=True)
    if separator is None:
        separator = _get_separator(lines)
    return read_lines(lines, separator=separator)


def read(filename, read_from_pickle=True, dump_file=True):
    """Read from .lvm file and by default cache the result for faster reading.

    See also specifications: http://www.ni.com/tutorial/4139/en/

    :param filename:            file which should be read
    :param read_from_pickle:    if True, return the cached result when the
                                file contents have been read before
    :param dump_file:           cache the result (significantly increases
                                performance of the next read)
    :return:                    dictionary with lvm data; a segment whose last
                                channel is ``Comment`` also holds ``comments``,
                                one string per row

    The cache is a pickle in the user's cache directory (``~/.cache/lvm_read``
    on Linux; set ``LVM_READ_CACHE_DIR`` to change it), named by a hash of the
    file contents. A ``<filename>.pkl`` next to the file, as written by
    versions up to 1.26, is never read: a pickle can run code when it is
    loaded, so only a cache this user wrote is trusted.

    Examples
    --------
    >>> import numpy as np
    >>> import urllib
    >>> filename = 'short.lvm' #download a sample file from github
    >>> sample_file = urllib.request.urlopen('https://github.com/ladisk/lvm_read/blob/master/data/'+filename).read()
    >>> with open(filename, 'wb') as f: # save the file locally
            f.write(sample_file)
    >>> lvm = lvm_read.read('short.lvm') #read the file
    >>> lvm.keys() #explore the dictionary
    dict_keys(['', 'Date', 'X_Columns', 'Time_Pref', 'Time', 'Writer_Version',...
    """
    if read_from_pickle or dump_file:
        cache_file = _cache_file(filename)
    if read_from_pickle:
        lvm_data = _lvm_pickle(cache_file)
        if lvm_data:
            return lvm_data
    lvm_data = _read_lvm_base(filename)
    if dump_file:
        _lvm_dump(lvm_data, cache_file)
    return lvm_data


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    da = read('data/with_comments.lvm',read_from_pickle=False)
    #da = read('data\with_empty_fields.lvm',read_from_pickle=False)
    print(da.keys())
    print('Number of segments:', da['Segments'])

    plt.plot(da[0]['data'])
    plt.show()

