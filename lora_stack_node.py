# -*- coding: utf-8 -*-
"""可视化 LoRA 堆。与 EasyUse 的 LORA_STACK 三元组及字符串语法兼容。"""
import os
from pathlib import Path
import io
import asyncio
import folder_paths
from aiohttp import web
from PIL import Image, ImageOps

EXTENSIONS = {'.safetensors', '.ckpt', '.pt', '.pth', '.bin'}
IMAGES = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp')


def preview_names(model):
    """按优先级列出模型允许使用的同目录预览文件名。"""
    for stem in (model.stem, model.stem + '.preview', model.name):
        for suffix in IMAGES:
            yield stem + suffix


def _thumbnail_version(stat):
    return f'{stat.st_mtime_ns:x}-{stat.st_ctime_ns:x}-{stat.st_size:x}'


def roots():
    return [str(Path(p).resolve()) for p in folder_paths.get_folder_paths('loras')]


def resolve_lora(name):
    p = Path(name)
    if not p.is_absolute():
        found = folder_paths.get_full_path('loras', name)
        if not found:
            raise FileNotFoundError('找不到 LoRA：' + name)
        p = Path(found)
    if not p.is_file() or p.suffix.lower() not in EXTENSIONS:
        raise ValueError('不是支持的 LoRA 文件：' + str(p))
    return str(p.resolve())


def canonical_name(path):
    for root in roots():
        try:
            rel = path.relative_to(root)
            # 多个 LoRA 根目录有同名文件时必须保留绝对路径，避免加载错文件
            name = str(rel)
            found = folder_paths.get_full_path('loras', name)
            if found and Path(found).resolve() == path:
                return name
        except ValueError:
            pass
    return str(path)


def browse(path=''):
    if not path:
        entries = list(dict.fromkeys(roots() + ([f'{chr(i)}:/' for i in range(65, 91)
                    if os.path.isdir(f'{chr(i)}:/')] if os.name == 'nt' else ['/'])))
        return {'path': '', 'parent': '', 'dirs': [{'name': p, 'path': p} for p in entries], 'files': []}
    p = Path(path).expanduser().resolve(strict=True)
    if not p.is_dir():
        raise ValueError('请选择目录')
    dirs, files = [], []
    # 单层读取，避免在整块硬盘递归扫描；用户通过目录逐级进入
    with os.scandir(p) as scan:
        entries = sorted(scan, key=lambda x: x.name.casefold())
    siblings = {x.name.casefold(): x for x in entries if x.is_file()}
    for item in entries:
        try:
            q = Path(item.path)
            if item.is_dir():
                dirs.append({'name': item.name, 'path': str(q)})
            elif item.is_file() and q.suffix.lower() in EXTENSIONS:
                thumb = next((siblings[name.casefold()] for name in preview_names(q)
                              if name.casefold() in siblings), None)
                version = None
                if thumb is not None:
                    try:
                        version = _thumbnail_version(thumb.stat())
                    except OSError:
                        thumb = None
                files.append({'name': q.name, 'value': canonical_name(q.resolve()),
                              'path': str(q), 'thumbnail': thumb.name if thumb else None,
                              'thumbnail_version': version, 'size': item.stat().st_size})
        except (OSError, ValueError):
            continue
    return {'path': str(p), 'parent': str(p.parent), 'dirs': dirs, 'files': files}


def thumbnail(model_path, image_name):
    model = Path(model_path)
    if not (model.is_absolute() and model.suffix.lower() in EXTENSIONS and model.is_file()):
        raise FileNotFoundError('LoRA 文件不存在')
    # 请求只允许读取该 LoRA 同目录下符合配对规则的图片。
    if image_name.casefold() not in {name.casefold() for name in preview_names(model)}:
        raise FileNotFoundError('没有同名预览图片')
    preview = model.parent / image_name
    with preview.open('rb') as source:
        version = _thumbnail_version(os.fstat(source.fileno()))
        with Image.open(source) as im:
            im.seek(0)
            resized = ImageOps.exif_transpose(im).convert('RGB')
        resized.thumbnail((384, 512))
        out = io.BytesIO()
        resized.save(out, 'JPEG', quality=82)
        if version != _thumbnail_version(os.fstat(source.fileno())):
            version = None
        return out.getvalue(), version


def register_routes():
    from server import PromptServer
    @PromptServer.instance.routes.get('/ruinode/loras/browse')
    async def listing(request):
        try:
            return web.json_response(await asyncio.to_thread(browse, request.query.get('path', '')),
                                     headers={'Cache-Control': 'no-store'})
        except (OSError, ValueError) as e:
            return web.json_response({'error': str(e)}, status=400)
    @PromptServer.instance.routes.get('/ruinode/loras/thumbnail')
    async def preview(request):
        try:
            data, version = await asyncio.to_thread(
                thumbnail, request.query.get('file', ''), request.query.get('image', '')
            )
            cache_control = 'no-cache'
            if version and request.query.get('v') == version:
                cache_control = 'private, max-age=604800, immutable'
            return web.Response(body=data, content_type='image/jpeg',
                                headers={'Cache-Control': cache_control})
        except FileNotFoundError:
            raise web.HTTPNotFound()
        except (OSError, ValueError, Image.DecompressionBombError):
            raise web.HTTPUnprocessableEntity()


class RuiLoraStack:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {'optional_lora_stack': ('LORA_STACK', {'tooltip': '可串联 EasyUse 或其他兼容的 LoRA 堆，接入项排在本节点选项之前。'})}
        for i in range(1, 11):
            optional[f'lora_{i}_name'] = ('STRING', {'default': 'None', 'tooltip': f'点击打开第 {i} 项可视化 LoRA 浏览器。按名称搜索并查看同名图片；支持任意服务端本机目录。'})
            for key, label in [('strength', '统一权重（simple）'), ('model_strength', '模型权重（advanced）'), ('clip_strength', 'CLIP 权重（advanced）')]:
                optional[f'lora_{i}_{key}'] = ('FLOAT', {'default': 1.0, 'min': -10., 'max': 10., 'step': .01,
                    'tooltip': f'第 {i} 项{label}。0 不产生影响，负值反向应用；模型与 LoRA 架构须匹配。'})
        return {'required': {
            'toggle': ('BOOLEAN', {'default': True, 'label_on': '启用', 'label_off': '关闭', 'tooltip': '总开关。关闭时返回空堆，不应用任何本节点或串联的 LoRA。'}),
            'mode': (['simple', 'advanced'], {'default': 'simple', 'tooltip': 'simple：模型与 CLIP 共用权重；advanced：分别设置两种权重。'}),
            'num_loras': ('INT', {'default': 1, 'min': 1, 'max': 10, 'tooltip': '当前启用的 LoRA 槽数量，最多 10 个。隐藏槽的选择仍会保存在工作流里。'})}, 'optional': optional}
    RETURN_TYPES = ('LORA_STACK',)
    RETURN_NAMES = ('lora_stack',)
    FUNCTION = 'stack'
    CATEGORY = 'Rui-Node🐶/LoRA🎨'

    def stack(self, toggle, mode, num_loras, optional_lora_stack=None, **kwargs):
        if toggle in (False, None, 'False'):
            return (None,)
        result = [tuple(x) for x in (optional_lora_stack or []) if x[0] != 'None']
        for i in range(1, int(num_loras) + 1):
            name = kwargs.get(f'lora_{i}_name', 'None')
            if not name or name == 'None':
                continue
            if mode == 'simple':
                model = clip = float(kwargs.get(f'lora_{i}_strength', 1.))
            else:
                model = float(kwargs.get(f'lora_{i}_model_strength', 1.))
                clip = float(kwargs.get(f'lora_{i}_clip_strength', 1.))
            result.append((name, model, clip))
        return (result,)


class RuiApplyLoraStack:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'lora_stack': ('LORA_STACK', {'tooltip': '接入可视化 LoRA 堆，按堆中的顺序应用。'}),
                            'model': ('MODEL', {'tooltip': '待应用 LoRA 的基础模型。须与所选 LoRA 的架构兼容。'})},
                'optional': {'optional_clip': ('CLIP', {'tooltip': '可选文本编码器；不连接时仅更新模型。'})}}
    RETURN_TYPES = ('MODEL', 'CLIP')
    RETURN_NAMES = ('model', 'clip')
    FUNCTION = 'apply'
    CATEGORY = 'Rui-Node🐶/LoRA🎨'

    def apply(self, lora_stack, model, optional_clip=None):
        import comfy.utils
        import comfy.sd
        clip = optional_clip
        for name, model_strength, clip_strength in (lora_stack or []):
            if name == 'None' or (model_strength == 0 and (clip is None or clip_strength == 0)):
                continue
            weights = comfy.utils.load_torch_file(resolve_lora(name), safe_load=True)
            model, clip = comfy.sd.load_lora_for_models(model, clip, weights, model_strength, clip_strength)
        return (model, clip)


class RuiLoraStackToString:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'lora_stack': ('LORA_STACK', {'tooltip': '将堆转成 <lora:名称:模型权重:CLIP权重>，空格分隔；空堆输出空字符串。'})}}
    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('LoRA string',)
    FUNCTION = 'convert'
    CATEGORY = 'Rui-Node🐶/LoRA🎨'
    def convert(self, lora_stack):
        return (' '.join(f'<lora:{name}:{model}:{clip}>' for name, model, clip in (lora_stack or [])),)


NODE_CLASS_MAPPINGS = {'RuiLoraStack': RuiLoraStack, 'RuiApplyLoraStack': RuiApplyLoraStack,
                       'RuiLoraStackToString': RuiLoraStackToString}
NODE_DISPLAY_NAME_MAPPINGS = {'RuiLoraStack': '可视化LoRA堆 / Visual LoRA Stack',
    'RuiApplyLoraStack': '应用LoRA堆 / Apply LoRA Stack', 'RuiLoraStackToString': 'LoRA堆转换为字符串 / LoRA Stack to String'}

# 在 ComfyUI 已建立的服务上注册；独立单测只使用上面的纯函数和类。
try:
    from server import PromptServer
    if PromptServer.instance is not None:
        register_routes()
except (ImportError, AttributeError):
    pass
