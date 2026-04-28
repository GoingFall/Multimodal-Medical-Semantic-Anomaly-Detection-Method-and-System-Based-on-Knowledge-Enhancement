import requests
import json
import time
import sys

BASE_URL = "http://127.0.0.1:8000/api/anomaly/detect"

TEST_CASES = [
    {
        "name": "显性语义冲突 (双肺清晰 vs 肺炎)",
        "text": "影像发现：双肺野清晰，透亮度正常，未见斑片状阴影。结论：左下肺大叶性肺炎。",
        "min_anomalies": 1,
        "min_confidence": 0.5,
        "min_time_ms": 5000 # 只要跑了模型，一般都在10s以上，5s是保守下限
    },
    {
        "name": "临床逻辑不一致 (胸痛正常 vs AMI)",
        "text": "主诉：患者急性胸痛2小时。辅助检查：心肌酶谱及动态心电图均在正常参考范围内。诊断建议：急性心肌梗死（AMI）。",
        "min_anomalies": 1,
        "min_confidence": 0.5,
        "min_time_ms": 3000 # 命中本体校验也会很快，但必须有异常
    },
    {
        "name": "隐性医学逻辑矛盾 (纵隔居中 vs 张力性气胸)",
        "text": "描述：胸部平片示纵隔位置居中，气管无受压移位，双肺透亮度对称。诊断：右侧大量张力性气胸。",
        "min_anomalies": 1,
        "min_confidence": 0.5,
        "min_time_ms": 3000
    }
]

def run_smoke_test():
    print(f"{'='*80}")
    print(f"{'GRADIENT SAMPLES SMOKE TEST (STRICT ASSERTIONS)':^80}")
    print(f"{'='*80}")
    
    all_pass = True
    for case in TEST_CASES:
        print(f"\n>>> TESTING: {case['name']}")
        print(f"    Input: {case['text'][:50]}...")
        
        try:
            t0 = time.time()
            resp = requests.post(BASE_URL, json={
                "text": case["text"],
                "anomaly_types": ["semantic_contradiction", "logical_inconsistency"]
            }, timeout=120)
            dt_ms = int((time.time() - t0) * 1000)
            
            if resp.status_code != 200:
                print(f"    FAIL ❌: HTTP {resp.status_code}")
                all_pass = False
                continue
                
            data = resp.json()
            anomalies = data.get("anomalies", [])
            conf = data.get("overall_confidence", 0.0)
            status = data.get("status", "")
            proc_time = data.get("processing_time_ms", 0)

            # --- 断言逻辑 ---
            assertions = [
                (status == "ok", f"Status should be 'ok', got '{status}'"),
                (len(anomalies) >= case["min_anomalies"], f"Anomalies count {len(anomalies)} < {case['min_anomalies']}"),
                (conf >= case["min_confidence"], f"Overall confidence {conf:.3f} < {case['min_confidence']}"),
                (proc_time >= case["min_time_ms"], f"Processing time {proc_time}ms < {case['min_time_ms']}ms (Stub mode detected?)")
            ]
            
            case_pass = True
            for ok, msg in assertions:
                if not ok:
                    print(f"    FAIL ❌: {msg}")
                    case_pass = False
                    all_pass = False
            
            if case_pass:
                print(f"    PASS ✅: {len(anomalies)} anomalies, conf={conf:.3f}, time={proc_time}ms")
            else:
                print(f"    Full Data: {json.dumps(data, ensure_ascii=False)[:200]}...")

        except Exception as e:
            print(f"    CRITICAL FAIL ❌: {e}")
            all_pass = False

    print(f"\n{'='*80}")
    if all_pass:
        print(f"{'FINAL RESULT: ALL GRADIENTS PASSED ✅':^80}")
        sys.exit(0)
    else:
        print(f"{'FINAL RESULT: SOME TESTS FAILED ❌':^80}")
        sys.exit(1)

if __name__ == "__main__":
    run_smoke_test()
