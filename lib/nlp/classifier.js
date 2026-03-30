/**
 * Intent Classifier menggunakan Naive Bayes
 * ==========================================
 * Mengklasifikasikan teks ke dalam intent yang sesuai
 */

const natural = require('natural');
const { preprocess } = require('./tokenizer');

class IntentClassifier {
  constructor() {
    this.classifier = new natural.BayesClassifier();
    this.trained = false;
    this.intents = [];
  }

  /**
   * Training classifier dari data intents
   * @param {Array} intentsData - Array of { tag, patterns[], responses[] }
   */
  train(intentsData) {
    this.intents = intentsData;

    for (const intent of intentsData) {
      for (const pattern of intent.patterns) {
        // Preprocess setiap pattern sebelum training
        const processed = preprocess(pattern);
        this.classifier.addDocument(processed, intent.tag);
      }
    }

    this.classifier.train();
    this.trained = true;
    console.log(`✅ Classifier trained dengan ${intentsData.length} intents`);
  }

  /**
   * Klasifikasi teks ke intent
   * @param {string} text - Teks yang akan diklasifikasikan
   * @returns {Object} - { intent, confidence, allClassifications }
   */
  classify(text) {
    if (!this.trained) {
      throw new Error('Classifier belum di-training! Panggil train() terlebih dahulu.');
    }

    const processed = preprocess(text);
    const classifications = this.classifier.getClassifications(processed);
    const topClass = classifications[0];

    // Hitung confidence score (normalisasi)
    const totalScore = classifications.reduce((sum, c) => sum + Math.exp(c.value), 0);
    const confidence = totalScore > 0 ? Math.exp(topClass.value) / totalScore : 0;

    return {
      intent: topClass.label,
      confidence: Math.round(confidence * 1000) / 1000,
      allClassifications: classifications.slice(0, 5).map(c => ({
        intent: c.label,
        confidence: Math.round((Math.exp(c.value) / totalScore) * 1000) / 1000
      }))
    };
  }

  /**
   * Simpan model ke file
   * @param {string} filepath - Path file untuk menyimpan model
   */
  save(filepath) {
    return new Promise((resolve, reject) => {
      this.classifier.save(filepath, (err) => {
        if (err) reject(err);
        else resolve();
      });
    });
  }

  /**
   * Load model dari file
   * @param {string} filepath - Path file model
   */
  load(filepath) {
    return new Promise((resolve, reject) => {
      natural.BayesClassifier.load(filepath, null, (err, classifier) => {
        if (err) reject(err);
        else {
          this.classifier = classifier;
          this.trained = true;
          resolve();
        }
      });
    });
  }
}

module.exports = IntentClassifier;
