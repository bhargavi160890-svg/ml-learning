# AI/ML Hackathon and Learning Summary

## Professional Summary

AI/ML practitioner with hands-on experience building solutions across computer vision, speech processing, natural language processing, retrieval-augmented generation, generative AI, time-series forecasting, and classic machine learning. Experienced with PyTorch, TensorFlow, Keras, LangChain, scikit-learn, FastAPI, Docker, AWS Lambda, Hugging Face, Render, ONNX, and Streamlit. Projects include end-to-end model development, deployment, debugging, memory optimization, retrieval engineering, evaluation, and technical documentation.

## Key Hackathon Projects

### Voice-Based E-Commerce Ordering System

**Workspace:** [Module 3 Final Hackathon](./Module_3/Final_Hackatron)

- Developed a voice-controlled ordering system that converts spoken digits into product categories and quantities.
- Built a speech digit classifier using PyTorch and MFCC-based audio features.
- Extracted 900 features per recording using Mel-Frequency Cepstral Coefficients and derivative features.
- Implemented a CNN using Conv1D, Batch Normalization, ReLU, pooling, and dropout layers.
- Fine-tuned the model using team-specific voice recordings.
- Integrated the trained model into `Order_model.py` and `Order.py`.
- Debugged model serialization, state-dictionary loading, dependency compatibility, and deployment issues.
- Created application and deployment documentation.

**Resume bullet:**

> Developed and deployed a voice-based e-commerce ordering solution using PyTorch, MFCC feature extraction, CNNs, and team-specific fine-tuning.

---

### Face Recognition, Face Similarity, and Expression Recognition

**Workspace:** [Module 4 Week 4](./Module_4/Week_4)

- Built a unified face application with facial similarity, identity recognition, and expression classification.
- Implemented a Siamese network using contrastive loss and Euclidean-distance embeddings.
- Combined Siamese embeddings with an SVM classifier for face recognition.
- Fine-tuned the Siamese model to reduce the domain gap between laboratory and real-world images.
- Improved verification accuracy from **71.6% to 77.4%** on unseen people.
- Increased the separation between same-person and different-person distances by **46%**.
- Built a custom seven-class expression recognition CNN.
- Compared baseline, transfer-learning, and experimental model configurations.
- Deployed the models through a FastAPI application packaged with Docker.
- Stored large model files on Hugging Face and versioned deployments with build arguments.

**Memory optimization achievements:**

- Reduced Siamese model memory usage from approximately **160 MB to 5 MB**.
- Reduced measured Docker memory usage from **381 MB to 226 MB**.
- Used model caching, memory-mapped loading, meta-device initialization, INT8 quantization, float16 checkpoints, CPU-only PyTorch, limited math threads, and allocator optimization.
- Validated the application under a Docker memory limit of 512 MB.

**Resume bullets:**

> Built a Docker-deployed face similarity, recognition, and expression recognition application using Siamese networks, SVM, CNNs, FastAPI, and PyTorch.

> Diagnosed and resolved a 512 MB deployment memory issue, reducing Siamese model memory usage from approximately 160 MB to 5 MB.

> Fine-tuned face embeddings on unseen identities and improved verification accuracy from 71.6% to 77.4%.

---

### Retrieval-Augmented Generation Document Assistant

**Workspace:** [RAG Project Files](./Module_4/Week_4)

- Built a document question-answering application using LangChain and AST course documents.
- Developed a pipeline using `PyPDFLoader`, text splitting, Hugging Face embeddings, Chroma, and Groq-hosted LLMs.
- Implemented hash-based chunk IDs to prevent duplicate re-embedding.
- Compared chunk sizes and introduced multi-granularity chunking.
- Compared similarity search and MMR retrieval and documented their trade-offs.
- Added multi-turn conversation memory, source citations, groundedness checks, and query correction.
- Added prompt-injection protection and domain-controlled web-search fallback.
- Built a Streamlit interface with retrieval controls, source display, feedback, and chat history.
- Added JSONL logging for questions, answers, groundedness, and chunk-level feedback.
- Diagnosed weak retrieval using similarity scores and improved the relevant retrieval rate.

**Resume bullets:**

> Developed a LangChain RAG application for grounded document question answering using PDF loaders, Hugging Face embeddings, Chroma, and Groq LLMs.

> Improved retrieval quality using hash-based chunk IDs, multi-granularity chunking, retrieval-score analysis, and configurable retrieval methods.

> Added grounding verification, prompt-security controls, web-search gating, source citations, conversation memory, and feedback capabilities.

---

### Weather Classification and Conditional Image Generation

**Workspace:** [Module 4 Week 2](./Module_4/Week-2)

- Performed multi-class weather image classification using transfer learning.
- Experimented with VGG16, ResNet, MobileNetV2, EfficientNet, ensemble methods, and knowledge distillation.
- Applied test-time augmentation and ONNX deployment.
- Built a conditional GAN for weather image generation.
- Compared model architectures and optimization approaches.
- Documented experiments and decisions in learning-journal presentations.

**Resume bullet:**

> Applied transfer learning, model ensembling, knowledge distillation, test-time augmentation, ONNX deployment, and conditional GAN techniques to weather classification and generation.

---

### Alexa Zodiac and Book Recommendation Chatbot

**Workspace:** [Module 2 Main Hackathon](./Module_2/Module_2_main_hackatron)

- Built an Alexa voice skill for zodiac guidance and book recommendations.
- Designed intents, utterances, and interaction flows.
- Implemented an AWS Lambda backend.
- Used zodiac and book datasets to generate personalized responses.
- Documented deployment and debugging improvements.

**Resume bullet:**

> Developed an Alexa chatbot using voice interaction models, Lambda functions, JSON configurations, and personalized recommendation datasets.

---

### Speech Emotion Recognition

**Workspace:** [Module 3 Speech and LSTM Work](./Module_3/Week_4_LSTMSPEECH)

- Extracted MFCC features from speech audio.
- Built and compared TensorFlow and PyTorch approaches.
- Applied RNN and LSTM concepts to sequential audio data.
- Studied the relationship between audio feature extraction and deep-learning sequence models.

**Resume bullet:**

> Processed speech audio using MFCC features and trained deep-learning models for speech emotion recognition.

---

### Time-Series Forecasting

**Workspace:** [Module 3 Time-Series and RNN Work](./Module_3/Week_2_Time_Series_RNN)

- Built forecasting solutions using ARIMA and recurrent neural networks.
- Worked with Bitcoin price forecasting and the Wind Turbine SCADA dataset.
- Used Keras Sequential, Functional, and Subclassing model-building approaches.
- Compared Keras and PyTorch development patterns.
- Completed hand-calculation exercises for time-series forecasting concepts.

**Resume bullet:**

> Built ARIMA and deep-learning time-series models for financial and industrial forecasting applications.

---

### CNN and Deep-Learning Foundations

**Workspace:** [Module 3 CNN Work](./Module_3/Week_1_CNN_BP)

- Built MLP and CNN models using PyTorch.
- Completed FashionMNIST, alphabet, traffic-sign, instrument, and backpropagation projects.
- Studied convolution operations and CNN architecture visualization.
- Studied image denoising using U-Net and ResNet concepts.
- Created technical notes, interview guides, and practice documentation.

**Resume bullet:**

> Developed and evaluated MLP/CNN solutions for image classification and feature-learning tasks using PyTorch.

---

### Classic Machine Learning and NLP

**Workspace:** [Module 2](./Module_2)

- Applied regression, classification, decision trees, random forests, KNN, SVM, and ensemble methods.
- Used PCA and eigenfaces for dimensionality reduction and face recognition.
- Used K-means, hierarchical clustering, DBSCAN, and t-SNE for unsupervised learning.
- Built a Titanic classification solution and completed data-munging projects.
- Applied Bag-of-Words and Word2Vec to news and aptitude-text classification.
- Built author identification and customer segmentation solutions.

**Resume bullet:**

> Applied supervised, unsupervised, dimensionality-reduction, clustering, and NLP techniques to classification and text-analysis problems.

