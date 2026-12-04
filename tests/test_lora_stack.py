import importlib.util
import tempfile
import unittest
from unittest.mock import patch
import sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, 'E:/Comfyui-T8/ComfyUI')
spec = importlib.util.spec_from_file_location('rui_lora_test', Path(__file__).parents[1] / 'lora_stack_node.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class LoraTests(unittest.TestCase):
    def test_stack_modes_order_disable(self):
        n=m.RuiLoraStack()
        args=dict(lora_1_name='a.safetensors',lora_1_strength=1.3,lora_1_model_strength=.8,lora_1_clip_strength=.4,
                  lora_2_name='None',lora_3_name='b.safetensors',lora_3_strength=-.5)
        self.assertEqual(n.stack(True,'simple',3,[('up',1,1)],**args)[0], [('up',1,1),('a.safetensors',1.3,1.3),('b.safetensors',-.5,-.5)])
        self.assertEqual(n.stack(True,'advanced',1,**args)[0], [('a.safetensors',.8,.4)])
        self.assertIsNone(n.stack(False,'simple',1,**args)[0])
        self.assertEqual(m.RuiLoraStackToString().convert([('a',1.0,.5)])[0], '<lora:a:1.0:0.5>')
        self.assertEqual(m.RuiLoraStackToString().convert(None), ('',))

    def test_browser_external_pair_and_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp); (p/'模型.safetensors').write_bytes(b'test'); (p/'不显示.txt').write_text('no'); (p/'子目录').mkdir()
            Image.new('RGB',(800,500),'red').save(p/'模型.PNG')
            with patch.object(m,'roots',return_value=[]):
                d=m.browse(temp)
            self.assertEqual(len(d['files']),1);self.assertEqual(d['dirs'][0]['name'],'子目录')
            f=d['files'][0];self.assertEqual(f['value'],str((p/'模型.safetensors').resolve()))
            self.assertEqual(m.resolve_lora(f['value']),f['value'])
            self.assertEqual(f['thumbnail'], '模型.PNG')
            # 图片接口可以在未浏览该目录的进程里直接生成匹配预览。
            isolated = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(isolated)
            data, version = isolated.thumbnail(f['path'], f['thumbnail'])
            self.assertTrue(data.startswith(b'\xff\xd8'))
            self.assertEqual(f['thumbnail_version'], version)
            with self.assertRaises(FileNotFoundError):
                isolated.thumbnail(f['path'], '../模型.PNG')
            with self.assertRaises(ValueError):m.resolve_lora(str(p/'不显示.txt'))

    def test_thumbnail_version_changes_when_image_is_replaced(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'roots', return_value=[]):
            p = Path(temp)
            model = p / 'style.safetensors'
            model.touch()
            image = p / 'style.png'
            Image.new('RGB', (50, 30), 'red').save(image)
            before = m.browse(temp)['files'][0]['thumbnail_version']
            self.assertEqual(before, m.browse(temp)['files'][0]['thumbnail_version'])

            Image.new('RGB', (250, 150), 'blue').save(image)
            after = m.browse(temp)['files'][0]['thumbnail_version']
            self.assertNotEqual(before, after)
            self.assertEqual(after, m.thumbnail(str(model), image.name)[1])

            image.unlink()
            self.assertIsNone(m.browse(temp)['files'][0]['thumbnail_version'])

    def test_apply_sequential_and_optional_clip(self):
        import comfy.sd
        import comfy.utils
        seen=[]
        def apply(model,clip,weights,ms,cs):
            seen.append((model,clip,ms,cs));return model+'+',None if clip is None else clip+'+'
        with patch.object(m,'resolve_lora',side_effect=lambda x:x),patch.object(comfy.utils,'load_torch_file',return_value={}),patch.object(comfy.sd,'load_lora_for_models',side_effect=apply):
            n=m.RuiApplyLoraStack()
            self.assertEqual(n.apply([('a',1,2),('b',3,4)],'M','C'),('M++','C++'))
            self.assertEqual(seen[1],('M+','C+',3,4))
            self.assertEqual(n.apply([('a',1,2)],'M'),('M+',None))
            self.assertEqual(n.apply(None,'M','C'),('M','C'))

    def test_all_tooltips(self):
        for c in m.NODE_CLASS_MAPPINGS.values():
            for group in c.INPUT_TYPES().values():
                for name,spec in group.items():self.assertTrue(spec[1].get('tooltip'),name)

if __name__=='__main__':unittest.main()
