from predict import predict

strong_mix={'cement':540,'slag':0,'flyash':0,'water':162,
            'superplasticizer':2.5,'coarseaggregate':1040,
            'fineaggregate':676,'age':28}

def test_strong_mix_passes():
    status,probability=predict(strong_mix)
    assert status=='Pass'

def test_probability_is_between_0_and_1():
    status,probability=predict(strong_mix)
    assert 0<=probability<=1

