import pandas as pd
import numpy as np

sample_data = pd.DataFrame({
    'narration': [
        'Purchase at Baby Store - Pampers diapers',
        'Pharmacy - Baby lotion and wipes',
        'Supermarket - Bread milk eggs',
        'Uber ride to downtown',
        'Doctor consultation fee',
        'Gas station fuel',
        'Unknown merchant XYZ123',
        'Coffee shop morning coffee',
        'Gym membership monthly',
        'Netflix subscription'
    ] * 10,
    'amount': np.random.uniform(10, 500, 100)
})

sample_data.to_csv('data/sample_transactions.csv', index=False)