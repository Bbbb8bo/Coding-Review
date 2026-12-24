"""Offline unit tests for clip isolation. No external programs or datasets required."""
import io
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib
from dataclasses import replace

import numpy as np
from temporal_review import ucf_engineering as uc


def atom(name, data):
    return name + struct.pack('<I',len(data)) + data + b'\0'*(len(data)%2)


def fake_header(rate, scale, usec, count=26):
    avih=struct.pack('<10I', usec,0,0,0,count,0,0,0,320,240)
    stream=b'vidsXVID'+bytes(12)+struct.pack('<4I',scale,rate,0,count)
    hdr=atom(b'avih',avih)+atom(b'LIST',b'strl'+atom(b'strh',stream))
    return atom(b'RIFF', b'AVI '+atom(b'LIST',b'hdrl'+hdr))


class SourceCheck(unittest.TestCase):
    def test_archive_library_must_be_loadable(self):
        with patch.object(uc.ctypes.util, 'find_library', return_value='libarchive.so.13'), \
             patch.object(uc.ctypes, 'CDLL', side_effect=OSError):
            with self.assertRaisesRegex(ValueError, 'libarchive unavailable'):
                uc.resolve_archive_library()

    def test_archive_library_candidate_is_loaded(self):
        with tempfile.NamedTemporaryFile(suffix='.so') as stream:
            with patch.object(uc.ctypes, 'CDLL', return_value=object()) as load:
                self.assertEqual(uc.resolve_archive_library(stream.name), stream.name)
                load.assert_called_once_with(stream.name)

    def test_ffmpeg_passthrough_option_is_legacy_compatible(self):
        self.assertEqual(uc.PASSTHROUGH_SYNC, ('-vsync', '0'))

    def test_known_rates(self):
        for rate,scale,t in [(25,1,40000),(30000,1001,33366)]:
            self.assertEqual(uc.metadata(fake_header(rate,scale,t)),(26,'XVID',0,rate,scale,t))

    def test_headers(self):
        for raw in (fake_header(30,1,33333),fake_header(25,1,33366),fake_header(25,1,40000,19),
                    fake_header(25,1,40000)[:-4]):
            with self.assertRaises(ValueError):
                uc.metadata(raw)

    def test_exact_member_boundary(self):
        name=b'UCF-101/Example/v_Example_g04_c02.avi'
        crc=zlib.crc32(b'XYZ')
        head=uc.block(0x74,0x80c0,struct.pack('<IIBIIBBHI',3,3,2,crc,0,20,48,len(name),32)+name)
        item=uc.Member(name.decode(),20,len(head),3,3,f'{crc:08x}',48)
        buffer=io.BytesIO(bytes(20)+head+b'XYZ'+b'not authorized')
        n=len(buffer.getvalue())
        for x in (replace(item,crc='ffffffff'),replace(item,offset=21)):
            with self.assertRaises(ValueError):
                uc.single_member(buffer,x,{item},n)
            self.assertEqual(buffer.tell(),0)
        with self.assertRaises(ValueError):
            uc.single_member(buffer,item,{item},20+len(head)+2)
        result=uc.single_member(buffer,item,{item},n)
        self.assertEqual(buffer.tell(),20+len(head)+3)
        self.assertEqual(result,uc.SINGLE+head+b'XYZ'+uc.END)

    def test_history_boundary(self):
        h=np.zeros((10,1,64,64),dtype=np.uint8)
        h[8,0,20:30,19:29]=255
        h[9,0,20:30,20:30]=255
        pred,_=uc.check_flow(h)
        h[:8]=207
        changed,_=uc.check_flow(h)
        np.testing.assert_array_equal(pred,changed)
        with self.assertRaises(ValueError):
            uc.check_flow(np.tile(h,(2,1,1,1)))
