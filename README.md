<div align="center">

<img src="assets/chatgpt-sentiment-analysis-cover.png" alt="ChatGPT Sentiment Analysis cover" width="100%" />

# ChatGPT Sentiment Analysis

**Deep-learning sentiment classifier for 219K tweets about ChatGPT, comparing CNN and Bi-LSTM models with GloVe embeddings.**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/NLTK-154F5B?style=for-the-badge" alt="NLTK" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
</p>

</div>

---

## 📖 About

This project performs sentiment analysis on tweets about ChatGPT, the language model developed by OpenAI. The dataset contains **219,294 tweets** collected over a month, and each tweet is labelled **good** (positive), **bad** (negative) or **neutral**. It was built for the *Natural Language Processing* course at FCAI, Cairo University.

## 🎯 Project Objectives

1. Practise text classification with deep-learning models and word embeddings.
2. Build a sentiment classifier for ChatGPT tweets.
3. Evaluate the classifier on a held-out testing set.
4. Compare CNN and Bi-LSTM models across several hyper-parameter trials.
5. Use the trained model to predict the sentiment of new tweets.

## 🗂️ Dataset

The data is a single CSV file (`original data/file.csv`) with the tweet text and its label.

| Label | Meaning | Tweets |
|---|---|---:|
| 👎 **bad** | Negative opinions, dissatisfaction or criticism of ChatGPT | 107,796 |
| 👍 **good** | Positive opinions, satisfaction or enthusiasm | 56,011 |
| 😐 **neutral** | No strong sentiment or opinion | 55,487 |

Some examples from the dataset:

| Tweet | Label |
|---|:-:|
| ChatGPT about @kunalb11 - English essay writing is going to go for a toss! https://t.co/8t2GKX3Lcl | **bad** |
| Me: How are you doing?\n\nChatGPT: As a language model trained by OpenAI, I don't have the ability to feel emotions or have experiences. … | **good** |
| OpenAI ChatGPT: Optimizing Language Models for Dialogue https://t.co/KrH1kX3sZ6 | **neutral** |

<p align="center">
  <kbd><img src="Images/MajorityOfTweets.png" alt="Number of tweets per sentiment label" width="450" /></kbd>
</p>

Most tweets are negative, and the positive and neutral classes are close in size.

## 🔬 Project Phases

### Phase 1: Pre-processing and word embeddings

- Removing links, mentions, punctuation, stop-words and non-words
- Lower-casing
- Tokenisation and lemmatisation (NLTK)
- Word embeddings with pre-trained **GloVe 6B 300d** vectors over a 32,000-word vocabulary

The data is then split 80 / 20 into training and testing sets.

### Phase 2: Training and evaluation

Two model families are trained, each in five trials with different hyper-parameters:

- **CNN**: Embedding → up to 3 × Conv1D (128 filters) → Dense → Softmax
- **Bi-LSTM**: Embedding → (Conv1D) → Bidirectional LSTM (64–512 units) → Dense → Softmax

Each trial reports accuracy, precision, recall and F1, with accuracy and loss curves. [`Report.pdf`](Report.pdf) documents every architecture, hyper-parameter and result.

## 📊 Model Performance

| Model | Best trial | Training accuracy | **Testing accuracy** |
|---|---|---:|---:|
| CNN | Trial 4 (trainable embeddings) | 97.7% | **90.5%** |
| Bi-LSTM | Trial 5 (Conv1D + 256 units, Adam) | 96.8% | **91.1%** |

<table>
  <tr>
    <th>CNN: accuracy per trial</th>
    <th>Bi-LSTM: accuracy per trial</th>
  </tr>
  <tr>
    <td><kbd><img src="Images/CNN-Model(All-Trials-Accuracies).png" alt="CNN accuracy for each trial" /></kbd></td>
    <td><kbd><img src="Images/LSTM-Model(All-Trials-Accuracies).png" alt="Bi-LSTM accuracy for each trial" /></kbd></td>
  </tr>
</table>

### Best CNN model (Trial 4)

<p align="center">
  <kbd><img src="Images/CNN%20Model%20Accuracy%20and%20Loss%20(Trial%20No._4).png" alt="CNN trial 4 accuracy and loss curves" width="650" /></kbd>
</p>

### Best Bi-LSTM model (Trial 5)

<p align="center">
  <kbd><img src="Images/LSTM%20Model%20Accuracy%20and%20Loss%20(Trial%20No._5).png" alt="Bi-LSTM trial 5 accuracy and loss curves" width="650" /></kbd>
</p>

<details>
<summary><b>All trials compared</b></summary>
<br />

| Trial | CNN train | CNN test | Bi-LSTM train | Bi-LSTM test |
|---|---:|---:|---:|---:|
| 1 | 94.6 | 79.0 | 95.6 | 90.7 |
| 2 | 83.3 | 77.7 | 91.2 | 84.1 |
| 3 | 94.4 | 80.1 | 87.5 | 85.8 |
| 4 | **97.7** | **90.5** | 93.7 | 89.6 |
| 5 | 94.6 | 79.75 | **96.8** | **91.1** |

<p align="center">
  <kbd><img src="Images/CNN%20Table.png" alt="CNN trials comparison table" width="650" /></kbd>
  <br /><br />
  <kbd><img src="Images/LSTM%20Table.png" alt="Bi-LSTM trials comparison table" width="650" /></kbd>
</p>

</details>

## 💡 Notes from the Experiments

- `glove.6B.300d.txt` gave the best accuracy, compared with `glove.twitter` 200d and `glove.6B.100d`.
- The vocabulary has 32,000 words. A run with 15,000 words gave almost the same accuracy.
- Some models plateaued at a fixed accuracy, so they were trained for fewer epochs. Others could improve with more epochs, at the cost of much longer training.

## 🛠️ Tech Stack

| Area | Technologies |
|---|---|
| **Language** | Python 3 |
| **Deep learning** | TensorFlow, Keras (Conv1D, Bidirectional LSTM) |
| **NLP** | NLTK (tokenisation, lemmatisation, stop-words), GloVe 6B 300d embeddings |
| **Data & viz** | pandas, NumPy, scikit-learn, Matplotlib, Seaborn |
| **Environment** | Jupyter / Google Colab |

## 🚀 How to Use

1. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/KhaledAshrafH/ChatGPT-Sentiment-Analysis.git
   cd ChatGPT-Sentiment-Analysis
   pip install tensorflow keras nltk pandas numpy scikit-learn matplotlib seaborn
   python -m nltk.downloader punkt wordnet stopwords
   ```

2. Download **`glove.6B.300d.txt`** from the [Stanford GloVe page](https://nlp.stanford.edu/projects/glove/). The notebook loads it from `/content/` (Google Colab), so update the path if you run it locally.
3. Open `FinalChatGPT_SentimentAnalysis.ipynb` in Jupyter or Google Colab and run the cells in order. They pre-process the data, then train and evaluate the models.
4. The last cells classify a few sample tweets. To try your own text, change the `tweet` string in one of those cells and run it again.

See [`Report.pdf`](Report.pdf) for the full analysis.

## 🤝 Contributing

Contributions are welcome. If you find an issue or have an idea to improve the models' accuracy, open an issue or submit a pull request.

## 👥 Team

| Name | GitHub |
|---|---|
| Khaled Ashraf Hanafy | [@KhaledAshrafH](https://github.com/KhaledAshrafH) |
| Samah Moustafa Hussien | [@Samah-20190248](https://github.com/Samah-20190248) |

Thanks to **Dr. Hanaa Bayomi Ali** for supervising the NLP course at FCAI, Cairo University.

## 📄 License

Distributed under the **MIT License**. See [`LICENSE.md`](LICENSE.md) for details.

---

<div align="center">
  <sub>Built by <a href="https://github.com/KhaledAshrafH">Khaled Ashraf</a> &nbsp;·&nbsp; <a href="https://khaledashraf.vercel.app/en">Portfolio</a> &nbsp;·&nbsp; <a href="https://linkedin.com/in/5aleda4rf">LinkedIn</a></sub>
  <br />
  <sub>If you find this project useful, consider giving it a ⭐</sub>
</div>
