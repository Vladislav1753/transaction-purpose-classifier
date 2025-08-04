##  1.) Dataset Generation (`generate_dataset.py`)

To simulate a realistic classification task, a synthetic dataset of financial transaction descriptions was generated.

Each transaction is labeled with one of the following predefined categories:

* `rent`, `groceries`, `utilities`, `subscription`, `transportation`, `entertainment`, `dinner`, `salary`, `healthcare`, `education`, `travel`, `shopping`

The script uses a dictionary of templates for each transaction type and introduces controlled randomness to add variety and noise to the data:

* Around 90–110 examples are randomly generated for each class using representative textual patterns.
* Additional noise is introduced in 5% of the data to simulate incomplete or malformed records (e.g., `""`, `None`, `"?"`).

Here’s a high-level overview of the logic:

* A random transaction phrase is selected from each category.
* Optionally, one of the keywords like `"completed"`, `"done"`, or `"paid"` is appended to simulate real-world variation.
* A small proportion of records are deliberately corrupted with noise.

The final dataset is saved as a CSV file with the following columns:

* `purpose_text`: the raw transaction text
* `transaction_type`: the corresponding label

```bash
transactions.csv
├── purpose_text (str)
└── transaction_type (str)
```

##  2.) Data Preprocessing (`preprocessing.ipynb`)



This notebook is responsible for cleaning and transforming the raw transaction dataset into a format suitable for machine learning models.



### Input File

* `data/transactions.csv` — the raw generated dataset containing noisy or synthetic financial transaction descriptions and their corresponding categories.



### Preprocessing Steps

1. **Missing Data Removal**

   * All rows with `NaN` values in any column were dropped.

   ```python
   df.dropna(inplace=True)
   ```

2. **Short Text Filtering**

   * Transactions with text length ≤ 1 were removed as noise.
   * Length was calculated and stored in a new column:

   ```python
   df['purpose_text_length'] = df['purpose_text'].apply(len)
   df = df[df['purpose_text_length'] > 1]
   ```

3. **Lowercasing**

   * Converted all text to lowercase for normalization.

   ```python
   df['purpose_text'] = df['purpose_text'].apply(lambda x: x.lower())
   ```

4. **Lemmatization**

   * Words were lemmatized using `WordNetLemmatizer`.

   ```python
   df['purpose_text'] = df['purpose_text'].apply(wnl.lemmatize)
   ```


5. **Saving Cleaned Data**

   * Resulting DataFrame was reduced to only the relevant columns:

   ```python
   preprocessed_df = df[['purpose_text', 'transaction_type']]
   ```

   * Saved to `data/processed_transactions.csv`.


### Output File

* `data/processed_transactions.csv` — cleaned and filtered dataset.
