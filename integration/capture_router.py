"""Optional FastAPI router for native VRM-Motion-API embedding.
Copy into motion_api and include_router(make_capture_router(existing_auth_dependency)).
No model or GPU imports. Requires httpx. Single configured backend URL.
"""
import os, re
import httpx
from fastapi import APIRouter, Depends, Request, HTTPException
from fastapi.responses import StreamingResponse

def make_capture_router(auth_dependency):
    router=APIRouter(dependencies=[Depends(auth_dependency)])
    base=os.environ.get('VIDEO_TO_VRMA_URL','').rstrip('/')
    key=os.environ.get('VIDEO_TO_VRMA_API_KEY','')
    async def proxy(request:Request,tail:str=''):
        if not base or not key:raise HTTPException(503,'Capture backend not configured')
        if tail and not re.fullmatch(r'health|current|[0-9a-f]{32}(?:/(?:stop|stream|file|preview|pose))?',tail):raise HTTPException(404,'Unknown capture endpoint')
        path='/v1/motions/captures'+('/'+tail if tail else '')
        # Preserve only relevant headers; never forward client auth or host.
        headers={'Authorization':'Bearer '+key}
        if request.headers.get('content-type'):headers['Content-Type']=request.headers['content-type']
        client=httpx.AsyncClient(timeout=httpx.Timeout(15,read=None),follow_redirects=False)
        try:
            body=await request.body()
            if len(body)>65536:raise HTTPException(413,'Request too large')
            response=await client.send(client.build_request(request.method,base+path,headers=headers,content=body),stream=True)
        except HTTPException:
            await client.aclose();raise
        except httpx.HTTPError:
            await client.aclose();raise HTTPException(502,'Capture backend unavailable')
        async def stream():
            try:
                async for chunk in response.aiter_bytes():yield chunk
            finally:await response.aclose();await client.aclose()
        out={k:v for k,v in response.headers.items() if k.lower() in ('content-type','content-disposition','cache-control','x-accel-buffering')}
        return StreamingResponse(stream(),status_code=response.status_code,headers=out)
    router.add_api_route('/v1/motions/captures',proxy,methods=['POST'])
    router.add_api_route('/v1/motions/captures/{tail:path}',proxy,methods=['GET','POST'])
    return router
