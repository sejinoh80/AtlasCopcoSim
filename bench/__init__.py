"""7단계 비교 모델 (전통 머신러닝, 딥러닝). 지금 쓰는 모델(pdm.anomaly, pdm.rul)과 같은 데이터·채점으로 비교한다.

측정 DB만 읽고, 알람(scoring.alarms)·RUL 예측(scoring.predictions) 형식으로만 낸다. 어떤 구간이 정상인지 고르는 일은
학습 스크립트(scoring/)가 한다. 실물에 쓰기로 정한 모델만 pdm/으로 옮긴다.
"""
