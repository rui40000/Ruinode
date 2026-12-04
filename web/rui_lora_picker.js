import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

const style = document.createElement('style');
style.textContent = `
.rui-lora-overlay{position:fixed;inset:0;background:#000a;z-index:100000;display:grid;place-items:center;font:14px system-ui;color:#ececf1}
.rui-lora-dialog{position:relative;box-sizing:border-box;width:min(1240px,94vw);height:88vh;background:#191b21;border:1px solid #454955;border-radius:16px;display:flex;flex-direction:column;box-shadow:0 24px 100px #0009;overflow:hidden}
.rui-lora-dialog[data-fullscreen=true]{width:100%;height:100%;border-radius:0}
.rui-lora-dialog[data-fullscreen=true] .rui-lora-resize{display:none}
.rui-lora-resize{position:absolute;z-index:2;touch-action:none;user-select:none}
.rui-lora-resize[data-edge=n],.rui-lora-resize[data-edge=s]{left:12px;right:12px;height:7px;cursor:ns-resize}
.rui-lora-resize[data-edge=e],.rui-lora-resize[data-edge=w]{top:12px;bottom:12px;width:7px;cursor:ew-resize}
.rui-lora-resize[data-edge$=n],.rui-lora-resize[data-edge^=n]{top:0}
.rui-lora-resize[data-edge$=s],.rui-lora-resize[data-edge^=s]{bottom:0}
.rui-lora-resize[data-edge$=w]{left:0}.rui-lora-resize[data-edge$=e]{right:0}
.rui-lora-resize[data-edge=nw],.rui-lora-resize[data-edge=ne],.rui-lora-resize[data-edge=sw],.rui-lora-resize[data-edge=se]{width:14px;height:14px}
.rui-lora-resize[data-edge=nw],.rui-lora-resize[data-edge=se]{cursor:nwse-resize}
.rui-lora-resize[data-edge=ne],.rui-lora-resize[data-edge=sw]{cursor:nesw-resize}
.rui-lora-resize[data-edge=se]::after{content:'';position:absolute;right:3px;bottom:3px;width:8px;height:8px;border-right:2px solid #828da3;border-bottom:2px solid #828da3}
.rui-lora-head{box-sizing:border-box;height:36px;flex:0 0 36px;padding:0 14px;border-bottom:1px solid #373b45;display:flex;gap:6px;align-items:center;cursor:grab;user-select:none;touch-action:none}
.rui-lora-head:active{cursor:grabbing}
.rui-lora-dialog[data-fullscreen=true] .rui-lora-head{cursor:default}
.rui-lora-head strong{font-size:15px;flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rui-lora-dialog button{cursor:pointer;background:#323744;color:#eee;border:1px solid #4c5261;border-radius:7px;padding:8px 12px}
.rui-lora-dialog .rui-lora-head button{flex:none;padding:3px 8px;border-radius:4px;font-size:12px;line-height:16px;white-space:nowrap}
.rui-lora-dialog .rui-lora-toggle-preview[aria-pressed=true]{background:#284268;border-color:#779de2}
.rui-lora-toolbar{display:flex;gap:8px;padding:12px 20px;flex-wrap:wrap}.rui-lora-dialog input{background:#111319;border:1px solid #444b5a;color:#fff;border-radius:7px;padding:10px;min-width:80px}.rui-lora-path{flex:2}.rui-lora-search{flex:1}
.rui-lora-main{position:relative;display:flex;min-height:0;flex:1}.rui-lora-folders{width:220px;flex-shrink:0;overflow:auto;border-right:1px solid #373b45;padding:12px;display:flex;flex-direction:column;gap:6px}.rui-lora-folders[hidden]{display:none}.rui-lora-folders button{text-align:left;overflow-wrap:anywhere}
.rui-lora-content{flex:1;min-width:0;overflow:auto;padding:10px 12px}.rui-lora-grid{columns:180px;column-gap:8px}
.rui-lora-card{position:relative;break-inside:avoid;display:block;width:100%;padding:0!important;overflow:hidden;text-align:left;margin:0 0 8px;border-radius:5px!important;transition:border-color .15s;background:#242833!important}
.rui-lora-card:hover,.rui-lora-card:focus-visible{z-index:1;overflow:visible;border-color:#84a9ff!important;outline:2px solid #84a9ff}
.rui-lora-card[aria-pressed=true]{border-color:#88b7ff!important;box-shadow:0 0 0 2px #88b7ff}
.rui-lora-card img{display:block;width:100%;height:auto;min-height:48px;max-height:380px;object-fit:contain;background:#101218;border-radius:4px 4px 0 0}
.rui-lora-empty{height:146px;display:grid;place-items:center;color:#9ca9bc;font-size:24px;background:linear-gradient(140deg,#2c364a,#161c28);border-radius:4px 4px 0 0}
.rui-lora-caption{display:block;position:relative;height:44px}
.rui-lora-caption-label{position:absolute;inset:auto 0 0;box-sizing:border-box;min-height:100%;background:#242833;border-radius:0 0 4px 4px;padding:6px 8px}
.rui-lora-name{display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;overflow-wrap:anywhere;font-size:12px;line-height:16px}
.rui-lora-card:hover .rui-lora-name,.rui-lora-card:focus-visible .rui-lora-name{display:block;-webkit-line-clamp:unset}
.rui-lora-hover-preview{position:absolute;z-index:3;inset-block:12px;inset-inline-end:12px;width:min(43%,600px);display:flex;align-items:center;justify-content:flex-end;pointer-events:none}
.rui-lora-hover-preview[hidden]{display:none}
.rui-lora-hover-preview[data-side=left]{inset-inline:12px auto;justify-content:flex-start}
.rui-lora-hover-preview img{display:block;max-width:100%;max-height:100%;width:100%;height:auto;object-fit:contain;object-position:right center;filter:drop-shadow(0 4px 14px #000b)}
.rui-lora-hover-preview[data-side=left] img{object-position:left center}
.rui-lora-status{padding:10px 20px;color:#aeb9cb;border-top:1px solid #373b45;white-space:pre-wrap}
@media(max-width:650px){.rui-lora-folders{width:135px}.rui-lora-grid{columns:145px}.rui-lora-dialog{height:94vh}}
`;
document.head.append(style);
const el = (tag, cls, txt) => { const x=document.createElement(tag); if(cls)x.className=cls;if(txt!=null)x.textContent=txt;return x; };
let closeActive;
const directoryCache = new Map();
const MAX_CACHED_DIRECTORIES = 8;

const WINDOW_STORAGE_KEY = 'ruinode.loraPicker.window.v1';
let lastWindowState;

function loadWindowState() {
    try {
        lastWindowState ??= JSON.parse(localStorage.getItem(WINDOW_STORAGE_KEY));
    } catch {
        // 私密窗口或禁用存储时，页面内仍能记住窗口状态。
    }
    const box = lastWindowState?.box;
    const validBox = box && [box.left, box.top, box.width, box.height].every(Number.isFinite)
        && box.width > 0 && box.height > 0;
    return {box: validBox ? box : null, fullscreen: lastWindowState?.fullscreen === true};
}

function setupWindow(dialog, head, fullscreenButton) {
    const margin = 8;
    const state = loadWindowState();
    const clamp = (value, min, max) => Math.max(min, Math.min(value, max));
    const save = () => {
        lastWindowState = state;
        try {
            localStorage.setItem(WINDOW_STORAGE_KEY, JSON.stringify(state));
        } catch {
            // 浏览器禁用本地存储时保留页面内状态。
        }
    };
    const updateBox = ({left, top, width, height}) => {
        Object.assign(dialog.style, {
            position: 'absolute',
            left: left + 'px',
            top: top + 'px',
            width: width + 'px',
            height: height + 'px',
        });
    };

    const applyState = () => {
        dialog.dataset.fullscreen = String(state.fullscreen);
        fullscreenButton.textContent = state.fullscreen ? '退出全屏' : '全屏';
        fullscreenButton.setAttribute('aria-pressed', String(state.fullscreen));
        if (state.fullscreen || !state.box) {
            for (const prop of ['position', 'left', 'top', 'width', 'height']) {
                dialog.style.removeProperty(prop);
            }
            return;
        }
        const width = Math.min(state.box.width, window.innerWidth - 2 * margin);
        const height = Math.min(state.box.height, window.innerHeight - 2 * margin);
        updateBox({
            left: clamp(state.box.left, margin, window.innerWidth - width - margin),
            top: clamp(state.box.top, margin, window.innerHeight - height - margin),
            width,
            height,
        });
    };
    fullscreenButton.onclick = () => {
        state.fullscreen = !state.fullscreen;
        applyState();
        save();
    };

    let drag;
    const bindDrag = (target, edge) => {
        target.addEventListener('pointerdown', event => {
            if (event.button !== 0 || drag || state.fullscreen || event.target.closest('button')) return;
            event.preventDefault();
            event.stopPropagation();
            drag = {
                rect: dialog.getBoundingClientRect(),
                pointer: event.pointerId,
                x: event.clientX,
                y: event.clientY,
            };
            target.setPointerCapture(event.pointerId);
        });
        target.addEventListener('pointermove', event => {
            if (drag?.pointer !== event.pointerId || !target.hasPointerCapture(event.pointerId)) return;
            const {rect, x, y} = drag;
            const dx = event.clientX - x;
            const dy = event.clientY - y;
            if (!edge) {
                state.box = {
                    left: clamp(rect.left + dx, margin, window.innerWidth - rect.width - margin),
                    top: clamp(rect.top + dy, margin, window.innerHeight - rect.height - margin),
                    width: rect.width,
                    height: rect.height,
                };
                updateBox(state.box);
                return;
            }
            const minWidth = Math.min(460, rect.width);
            const minHeight = Math.min(360, rect.height);
            const left = edge.includes('w') ? clamp(rect.left + dx, margin, rect.right - minWidth) : rect.left;
            const right = edge.includes('e') ? clamp(rect.right + dx, rect.left + minWidth, window.innerWidth - margin) : rect.right;
            const top = edge.includes('n') ? clamp(rect.top + dy, margin, rect.bottom - minHeight) : rect.top;
            const bottom = edge.includes('s') ? clamp(rect.bottom + dy, rect.top + minHeight, window.innerHeight - margin) : rect.bottom;
            state.box = {left, top, width: right - left, height: bottom - top};
            updateBox(state.box);
        });
        target.addEventListener('lostpointercapture', event => {
            if (drag?.pointer !== event.pointerId) return;
            drag = undefined;
            save();
        });
    };

    bindDrag(head);
    for (const edge of ['n', 's', 'e', 'w', 'nw', 'ne', 'sw', 'se']) {
        const handle = el('div', 'rui-lora-resize');
        handle.dataset.edge = edge;
        handle.setAttribute('aria-hidden', 'true');
        bindDrag(handle, edge);
        dialog.append(handle);
    }
    applyState();
    window.addEventListener('resize', applyState);
    return () => {
        save();
        window.removeEventListener('resize', applyState);
    };
}

export function openLoraPicker(node, widget){
    closeActive?.();
    const overlay=el('div','rui-lora-overlay'), dialog=el('div','rui-lora-dialog');
    const pickerTitle = 'Rui的Lora选择器';
    dialog.role='dialog';dialog.setAttribute('aria-modal','true');dialog.setAttribute('aria-label',pickerTitle);
    const head=el('div','rui-lora-head'), title=el('strong',null,pickerTitle);
    const toggleFolders = el('button', 'rui-lora-toggle-folders', '收起目录');
    toggleFolders.setAttribute('aria-expanded', 'true');
    toggleFolders.setAttribute('aria-controls', 'rui-lora-folder-list');
    const togglePreview = el('button', 'rui-lora-toggle-preview', '悬停大图：关');
    togglePreview.type = 'button';
    togglePreview.setAttribute('aria-label', '悬停大图');
    togglePreview.setAttribute('aria-pressed', 'false');
    const fullscreen = el('button', 'rui-lora-fullscreen', '全屏');
    const close=el('button',null,'关闭 ×');head.append(title,toggleFolders,togglePreview,fullscreen,close);
    const bar=el('div','rui-lora-toolbar'), home=el('button',null,'盘符 / 根目录'),up=el('button',null,'上一级'), path=el('input','rui-lora-path'), go=el('button',null,'进入目录'), search=el('input','rui-lora-search'), clear=el('button',null,'不使用 LoRA');
    path.placeholder='输入本机目录，例如 E:\\Models\\loras';path.setAttribute('aria-label','目录路径');search.placeholder='搜索当前目录的 LoRA 名称';search.setAttribute('aria-label','搜索 LoRA');
    bar.append(home,up,path,go,search,clear);
    const main=el('div','rui-lora-main'),folders=el('nav','rui-lora-folders'),content=el('div','rui-lora-content'),grid=el('div','rui-lora-grid'),status=el('div','rui-lora-status','正在读取目录…');
    folders.id = 'rui-lora-folder-list';
    toggleFolders.onclick = () => {
        folders.hidden = !folders.hidden;
        toggleFolders.textContent = folders.hidden ? '展开目录' : '收起目录';
        toggleFolders.setAttribute('aria-expanded', String(!folders.hidden));
    };
    const hoverPreview = el('div', 'rui-lora-hover-preview');
    hoverPreview.hidden = true;
    hoverPreview.setAttribute('aria-hidden', 'true');
    const clearPreview = () => {
        hoverPreview.hidden = true;
        hoverPreview.replaceChildren();
    };
    let previewEnabled = false;
    togglePreview.onclick = () => {
        previewEnabled = !previewEnabled;
        togglePreview.textContent = previewEnabled ? '悬停大图：开' : '悬停大图：关';
        togglePreview.setAttribute('aria-pressed', String(previewEnabled));
        if (!previewEnabled) clearPreview();
    };
    const showPreview = (card, src) => {
        if (!previewEnabled) return;
        const bounds = card.getBoundingClientRect();
        const area = main.getBoundingClientRect();
        const onRight = bounds.left + bounds.width / 2 >= area.left + area.width / 2;
        hoverPreview.dataset.side = onRight ? 'left' : 'right';
        hoverPreview.hidden = true;
        const image = el('img');
        image.alt = '';
        image.onload = () => {
            if (hoverPreview.firstChild === image) hoverPreview.hidden = false;
        };
        hoverPreview.replaceChildren(image);
        image.src = src;
    };
    content.append(grid);main.append(folders,content,hoverPreview);dialog.append(head,bar,main,status);overlay.append(dialog);document.body.append(overlay);
    const stopWindow = setupWindow(dialog, head, fullscreen);
    const oldFocus=document.activeElement;let disposed=false,request=0,data={dirs:[],files:[]};
    const finish=()=>{disposed=true;stopWindow();overlay.remove();document.removeEventListener('keydown',key);if(closeActive===finish)closeActive=null;oldFocus?.focus?.();};
    const key=e=>{if(e.key==='Escape'){e.stopPropagation();finish();}};document.addEventListener('keydown',key);closeActive=finish;
    overlay.addEventListener('pointerdown',e=>e.stopPropagation());
    overlay.addEventListener('keydown',e=>{key(e);e.stopPropagation();});
    close.onclick=finish;overlay.onclick=e=>{if(e.target===overlay)finish();};
    const select=value=>{widget.value=value;widget.callback?.(value);node.graph?.setDirtyCanvas(true,true);finish();};clear.onclick=()=>select('None');
    const render=()=>{
        clearPreview();
        grid.replaceChildren();const q=search.value.trim().toLocaleLowerCase();const files=data.files.filter(f=>f.name.toLocaleLowerCase().includes(q));
        for(const f of files){
            const card=el('button','rui-lora-card');
            const name = f.name.replace(/\.[^.]+$/, '');
            card.setAttribute('aria-label', name);
            card.setAttribute('aria-pressed',String(widget.value===f.value));
            if(f.thumbnail){
                const im=el('img');
                const query=new URLSearchParams({file:f.path,image:f.thumbnail});
                if (f.thumbnail_version) query.set('v', f.thumbnail_version);
                im.loading='lazy';
                im.alt=f.name;
                im.onerror=()=>im.replaceWith(el('div','rui-lora-empty','预览加载失败'));
                im.src=api.apiURL('/ruinode/loras/thumbnail?'+query);
                card.append(im);
                card.addEventListener('pointerenter', () => showPreview(card, im.src));
                card.addEventListener('pointerleave', clearPreview);
            }else{
                card.append(el('div','rui-lora-empty','LoRA · 无预览'));
            }
            const caption = el('span', 'rui-lora-caption');
            const label = el('span', 'rui-lora-caption-label');
            label.append(el('span', 'rui-lora-name', name));
            caption.append(label);
            card.append(caption);
            card.onclick=()=>select(f.value);grid.append(card);
        }
        if(!files.length)grid.append(el('p',null,q?'没有匹配的 LoRA':'此目录没有支持的 LoRA 文件，请进入子目录。'));
        status.textContent=`${data.dirs.length} 个目录 · ${files.length} / ${data.files.length} 个 LoRA　|　缩略图取同目录同名图片　|　浏览的是 ComfyUI 服务器本机磁盘`;
    };
    const showDirectory = next => {
        const changedDirectory = data.path !== next.path;
        data = next;
        path.value = data.path;
        node.properties ||= {};
        node.properties.ruiLoraDirectory = data.path;
        folders.replaceChildren();
        for (const d of data.dirs) {
            const button = el('button', null, '📁 ' + d.name);
            button.title = d.path;
            button.onclick = () => { search.value = ''; load(d.path); };
            folders.append(button);
        }
        render();
        if (changedDirectory) content.scrollTop = 0;
    };
    const load = async p => {
        const id = ++request;
        const cached = directoryCache.get(p);
        if (cached) showDirectory(cached);
        else status.textContent = '正在读取目录…';
        try {
            const res = await api.fetchApi('/ruinode/loras/browse?path=' + encodeURIComponent(p));
            const next = await res.json();
            if (disposed || id !== request) return;
            if (!res.ok) throw Error(next.error || '目录读取失败');
            directoryCache.delete(next.path);
            directoryCache.set(next.path, next);
            if (directoryCache.size > MAX_CACHED_DIRECTORIES) {
                directoryCache.delete(directoryCache.keys().next().value);
            }
            // 目录没变化时保留卡片，避免重建已经显示的图片。
            if (!cached || JSON.stringify(cached) !== JSON.stringify(next)) showDirectory(next);
        } catch (err) {
            if (!disposed && id === request) status.textContent = '读取失败：' + err.message;
        }
    };
    search.oninput=render;go.onclick=()=>load(path.value.trim());path.onkeydown=e=>{if(e.key==='Enter')load(path.value.trim());};home.onclick=()=>load('');up.onclick=()=>load(data.parent||'');
    load(node.properties?.ruiLoraDirectory||'');search.focus();
}

function visibility(node){
    const mode=node.widgets.find(w=>w.name==='mode')?.value||'simple';
    const count=Number(node.widgets.find(w=>w.name==='num_loras')?.value||1);
    for(const w of node.widgets){const m=w.name.match(/^lora_(\d+)_(.+)$/);if(!m)continue;
        const shown=Number(m[1])<=count && (m[2]==='name'||(mode==='simple'?m[2]==='strength':m[2]!=='strength'));
        if(!w._ruiOriginal)w._ruiOriginal={type:w.type,computeSize:w.computeSize,draw:w.draw};
        if(shown){w.type=w._ruiOriginal.type;w.computeSize=w._ruiOriginal.computeSize;w.draw=w._ruiOriginal.draw;}
        else{w.type='rui_hidden';w.computeSize=()=>[0,-4];w.draw=()=>{};}
    }
    const size=node.computeSize();node.setSize([Math.max(node.size[0],360),size[1]]);node.graph?.setDirtyCanvas(true,true);
}
app.registerExtension({
    name:'Ruinode.VisualLoraStack',
    async beforeRegisterNodeDef(type,data){
        if(data.name!=='RuiLoraStack')return;
        const created=type.prototype.onNodeCreated;
        type.prototype.onNodeCreated=function(){const out=created?.apply(this,arguments);const node=this;
            for(const w of this.widgets||[]){
                w.label=({toggle:'开关',mode:'模式',num_loras:'LoRA 数量'})[w.name] || w.label;
                const labelMatch=w.name.match(/^lora_(\d+)_(name|strength|model_strength|clip_strength)$/);
                if(labelMatch)w.label='LoRA '+labelMatch[1]+' · '+({name:'名称',strength:'权重',model_strength:'模型权重',clip_strength:'CLIP 权重'})[labelMatch[2]];
                if(/^lora_\d+_name$/.test(w.name)){
                    w.type='rui_lora_picker';
                    w.draw=function(ctx,n,width,y,height){ctx.fillStyle='#222936';ctx.beginPath();ctx.roundRect(10,y,width-20,height||20,5);ctx.fill();ctx.fillStyle='#e7edf8';ctx.font='12px sans-serif';let s=String(this.value||'None').split(/[\\/]/).pop();if(s==='None')s='点击选择 LoRA…';while(s.length>1&&ctx.measureText(s).width>width-48)s=s.slice(0,-2)+'…';ctx.fillText(s,20,y+14);};
                    w.computeSize=width=>[width,24];
                    // 新版 LiteGraph 会先把 STRING 转为 TextWidget，内置 onClick
                    // 优先于旧式 mouse，因此只覆写 mouse 仍会弹 Value 输入框。
                    // onPointerDown 是内置控件分派之前的公开拦截点；返回 true
                    // 表示已接管，让真正的点击（松开且未拖动）打开素材库。
                    w.onPointerDown=(pointer)=>{
                        pointer.onClick=()=>openLoraPicker(node,w);
                        return true;
                    };
                    // 兼容尚未使用 CanvasPointer 分派的旧版前端。
                    w.mouse=(event)=>{if(event.type==='pointerdown'||event.type==='mousedown'){openLoraPicker(node,w);return true;}return true;};
                }
                if(w.name==='mode'||w.name==='num_loras'){const cb=w.callback;w.callback=function(){const out=cb?.apply(this,arguments);visibility(node);return out;};}
            }
            visibility(this);return out;
        };
        const configured=type.prototype.onConfigure;
        type.prototype.onConfigure=function(){const out=configured?.apply(this,arguments);visibility(this);return out;};
    }
});
