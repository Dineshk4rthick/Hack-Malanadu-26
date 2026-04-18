# test_history.py
import requests

machines = ['CNC_01', 'CNC_02', 'PUMP_03', 'CONVEYOR_04']

for m in machines:
    r = requests.get(f'http://localhost:3000/history/{m}')
    data = r.json()
    readings = data.get('readings', [])
    if readings:
        print(f'{m}: {len(readings)} readings')
        print(f'  fields : {list(readings[0].keys())}')
        print(f'  first  : {readings[0]}')
        print(f'  last   : {readings[-1]}')
        print()