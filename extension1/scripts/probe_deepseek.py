"""Authenticated, non-generation model-list probe. Never print API credentials."""
import json
import urllib.error
import urllib.request
from common import BASE, save_json, record_event
from api_credentials import load_deepseek_key


def main():
    request=urllib.request.Request('https://api.deepseek.com/models',headers={'Authorization':'Bearer '+load_deepseek_key()})
    try:
        with urllib.request.urlopen(request,timeout=60) as response:
            payload=json.load(response)
            status=response.status
    except urllib.error.HTTPError as e:
        print(json.dumps({'connected':False,'http_status':e.code,'error':'model-list request rejected; credential omitted'}),flush=True)
        raise SystemExit(1)
    except (urllib.error.URLError,TimeoutError):
        print(json.dumps({'connected':False,'error':'network or timeout; credential omitted'}),flush=True)
        raise SystemExit(2)
    result={'connected':True,'http_status':status,'base_url':'https://api.deepseek.com',
            'models':[m['id'] for m in payload.get('data',[])],'generation_requests':0}
    save_json(BASE/'results'/'deepseek_connectivity.json',result)
    record_event('deepseek_model_list_probed',models=result['models'],generation_requests=0)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
