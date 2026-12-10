import os
import uvicorn

if __name__ == '__main__':
    uvicorn.run('app.main:app', host='0.0.0.0', port=int(os.getenv('PORT', '8000')),
                workers=1, access_log=False, timeout_keep_alive=5, limit_concurrency=16)
