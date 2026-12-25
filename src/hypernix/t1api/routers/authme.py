"""``/authme`` — "who am I to this server?", as a page and as JSON.

New in **0.73.4**, for a T1 server reached over the internet (a
Cloudflare tunnel, a reverse proxy), where there is no keyless
trusted-network access and every client needs a key.

``GET /authme``
    A small page. Paste a T1 key, and it shows what the key is (type,
    scopes, expiry), which models it can call, and how to point an
    OpenAI client at this server's ``/ai/v1``. It can also exchange the
    key for a short-lived scoped token (``POST /auth/token``), which is
    what to hand to a client you trust less than yourself. The key stays
    in the page's memory: it is not stored, not put in a URL and not sent
    anywhere but this server.

``GET /authme/whoami``
    The same answer as JSON for ``Authorization: Bearer <key>``. 401
    without a key from anywhere that isn't keyless-trusted.

Off with ``T1_AUTHME_ENABLED=0``.
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from ..deps import get_auth_context, get_config, get_request_id
from ..errors import T1APIError

router = APIRouter(tags=["authme"])


def _enabled(request: Request) -> bool:
    return bool(getattr(get_config(request), "authme_enabled", True))


@router.get("/authme/whoami")
def whoami(request: Request):
    request_id = get_request_id(request)
    if not _enabled(request):
        return JSONResponse({"error": {"message": "/authme is off on this server (T1_AUTHME_ENABLED=0)."}},
                            status_code=404)
    try:
        ctx = get_auth_context(request, request.headers.get("authorization"))
    except T1APIError as exc:
        from ..app import _STATUS_FOR_CODE

        status = int(exc.http_status or _STATUS_FOR_CODE.get(exc.code, 401))
        return JSONResponse({"authenticated": False, "error": {"code": exc.code.value, "message": exc.message},
                             "request_id": request_id}, status_code=status)
    meta = ctx.key_meta
    keyless = str(ctx.key_id).startswith("trusted-")
    return {
        "authenticated": True,
        "keyless": keyless,
        "key_id": ctx.key_id,
        "key_type": getattr(getattr(meta, "key_type", None), "value", str(getattr(meta, "key_type", ""))),
        "scopes": sorted(getattr(s, "value", str(s)) for s in ctx.scopes),
        "is_admin": ctx.is_admin,
        "via_scoped_token": ctx.via_scoped_token,
        "expires_at": getattr(meta, "expires_at", None),
        "key_family": ctx.t2_family or "T1",
        "server": getattr(get_config(request), "server_name", "") or "",
        "openai_base_path": "/ai/v1",
        "request_id": request_id,
    }


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HyperNix T1 · authme</title>
<style>
:root{color-scheme:light dark;--bg:#0f1115;--fg:#e8e8ea;--mute:#9aa0aa;--card:#181b22;--line:#2a2f3a;--acc:#e0455b}
@media (prefers-color-scheme:light){:root{--bg:#f6f6f8;--fg:#15171c;--mute:#5b616c;--card:#fff;--line:#dfe2e8}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:720px;margin:0 auto;padding:32px 20px}h1{font-size:22px;margin:0 0 4px}p.sub{color:var(--mute);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:0 0 16px}
label{display:block;font-weight:600;margin:0 0 6px}input{width:100%;padding:10px 12px;border-radius:8px;border:1px solid var(--line);
background:transparent;color:inherit;font:14px ui-monospace,monospace}
button{margin-top:10px;padding:9px 16px;border:0;border-radius:8px;background:var(--acc);color:#fff;font-weight:600;cursor:pointer}
button.ghost{background:transparent;border:1px solid var(--line);color:inherit}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:0}dt{color:var(--mute)}dd{margin:0;word-break:break-all}
pre{background:rgba(127,127,127,.12);padding:12px;border-radius:8px;overflow:auto;font-size:13px;margin:8px 0 0}
.err{color:var(--acc)}.hide{display:none}small{color:var(--mute)}
</style></head><body><main>
<h1>HyperNix T1 &middot; authme</h1>
<p class="sub">Check a T1 key against this server and get what you need to use its OpenAI API.</p>
<div class="card">
<form id="f" autocomplete="off"><label for="k">T1 key</label>
<input id="k" type="password" placeholder="T1_..." spellcheck="false">
<button type="submit">Check key</button>
<small> The key stays in this page. It isn't saved or put in the address.</small></form>
<p id="e" class="err hide"></p></div>
<div id="r" class="hide">
<div class="card"><dl id="d"></dl></div>
<div class="card"><label>Models</label><div id="m"><small>Loading…</small></div></div>
<div class="card"><label>Use it</label>
<small>Base URL</small><pre id="base"></pre>
<small>curl</small><pre id="curl"></pre>
<small>Python (openai)</small><pre id="py"></pre></div>
<div class="card"><label>Short-lived token</label>
<small>A token that works like the key for a while, for a client you'd rather not give the key to.</small><br>
<select id="ttl"><option value="3600">1 hour</option><option value="21600">6 hours</option><option value="86400">24 hours</option></select>
<button id="tk" class="ghost" type="button">Make token</button><pre id="tok" class="hide"></pre></div>
</div>
<script>
const $=id=>document.getElementById(id);let key="";
const base=location.origin+"/ai/v1";
function err(t){$("e").textContent=t;$("e").classList.toggle("hide",!t)}
function row(k,v){const dt=document.createElement("dt");dt.textContent=k;const dd=document.createElement("dd");dd.textContent=v;$("d").append(dt,dd)}
$("f").onsubmit=async ev=>{ev.preventDefault();key=$("k").value.trim();err("");$("r").classList.add("hide");$("d").textContent="";
 if(!key){err("Paste a key first.");return}
 let r;try{r=await fetch("/authme/whoami",{headers:{Authorization:"Bearer "+key}})}catch(x){err("Couldn't reach the server.");return}
 const j=await r.json().catch(()=>({}));
 if(!r.ok||!j.authenticated){err((j.error&&j.error.message)||("The server said "+r.status+"."));return}
 row("Key",j.key_id);row("Type",j.key_type+(j.is_admin?" (admin)":""));row("Scopes",(j.scopes||[]).join(", ")||"none");
 row("Expires",j.expires_at?new Date(j.expires_at*1000).toLocaleString():"never");if(j.server)row("Server",j.server);
 $("base").textContent=base;
 $("curl").textContent=`curl ${base}/chat/completions \\
  -H "Authorization: Bearer $T1_KEY" -H "Content-Type: application/json" \\
  -d '{"model":"default","messages":[{"role":"user","content":"Hi"}]}'`;
 $("py").textContent=`import os
from openai import OpenAI
client = OpenAI(base_url="${base}", api_key=os.environ["T1_KEY"])
reply = client.chat.completions.create(model="default",
    messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)`;
 $("r").classList.remove("hide");
 const mr=await fetch(base+"/models",{headers:{Authorization:"Bearer "+key}}).catch(()=>null);
 const mj=mr&&mr.ok?await mr.json():null;$("m").textContent="";
 if(!mj||!mj.data.length){$("m").textContent=mj?"No models are available to this key right now.":"Couldn't list models.";return}
 const ul=document.createElement("ul");for(const x of mj.data){const li=document.createElement("li");li.textContent=x.id;ul.append(li)}$("m").append(ul)};
$("tk").onclick=async()=>{if(!key)return;const r=await fetch("/auth/token",{method:"POST",headers:{"Content-Type":"application/json"},
 body:JSON.stringify({key,ttl_seconds:parseInt($("ttl").value,10)})}).catch(()=>null);const j=r?await r.json().catch(()=>({})):{};
 $("tok").classList.remove("hide");$("tok").textContent=r&&r.ok?j.token+"\n\nexpires "+new Date(j.expires_at*1000).toLocaleString()
 :((j.error&&j.error.message)||"Couldn't make a token.")};
</script></main></body></html>"""


@router.get("/authme", response_class=HTMLResponse)
def authme_page(request: Request):
    if not _enabled(request):
        return HTMLResponse("Not found", status_code=404)
    return HTMLResponse(_PAGE, headers={"Content-Security-Policy":
                                        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                        "connect-src 'self'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'"})


__all__ = ["router"]
