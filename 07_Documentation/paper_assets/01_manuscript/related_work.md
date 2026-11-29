## 2. Related work

This section describes only what the cited works report. Our own findings are in §§6–7.

**IoT traffic fingerprinting.**
- IoT Sentinel identifies device types from network traffic for security enforcement [2].
- Sivanathan et al. instrumented a smart environment with 28 IoT devices and classified them from statistical traffic attributes, such as activity cycles, port numbers, signalling patterns and cipher suites, reporting over 99 % accuracy [3].
- PingPong extracts packet-level signatures of smart-home device events (for example, a bulb turning on or off) from encrypted traffic [1]. Its public captures are the dataset used here.

**Traffic shaping and its limits.**
- Apthorpe et al. study traffic shaping to keep smart-home activity private [4].
- In website fingerprinting, Dyer et al. showed that nine known countermeasures can be defeated by simple attacks using coarse features such as total time and bandwidth. They conclude that bandwidth-efficient, general-purpose countermeasures are unlikely to provide the intended security [5].
- WTF-PAD adapts adaptive padding to Tor. It reported reducing a state-of-the-art attack's closed-world accuracy from 91 % to 20 % with zero latency overhead [6].
- Deep Fingerprinting showed that deep-learning attacks undermine such website-fingerprinting defences [7].
- Nasr et al. evade DNN-based traffic classifiers with "blind" adversarial perturbations that change packet timing and sizes and insert dummy packets [8].

Together, these motivate the distinction we draw between frozen and **adaptive** (retrained) attackers.

**Learned traffic defences.** These works differ in method, and only [20] and [21] use reinforcement learning:
- *RL-based shaping and defence.* Amoeba trains a reinforcement-learning agent, using only a flow classifier's decisions, to reshape flows so that ML-based censorship classifiers misclassify them [20]. KimeraPAD trains a deep-RL agent to generate perturbations that confuse a website-fingerprinting classifier, and injects dummy packets in real time with randomness intended to resist adversarial training [21].
- *Adversarial traces (not RL).* Mockingbird generates adversarial traces against deep-learning website fingerprinting, and is evaluated against an attacker hardened by adversarial training [22].
- *Smart-home IoT traffic privacy.* PrivacyGuard combines GAN-assisted IoT traffic-signature learning, LSTM-based artificial signature injection and partial traffic reshaping to obfuscate smart-home traffic, balancing data utility against the user's privacy preference [23].

CC-PPO, like [20] and [21], learns a shaping policy against a classifier. Our evaluation concentrates on a hard byte budget, operator-profile conditioning and attackers retrained on the shaped traffic. We did not compare against any of these methods experimentally, so we make no claim about relative performance.

**Learning methods.**
- **Random Forests** combine tree predictors built on independent random vectors [9].
- **PPO** optimises a clipped surrogate objective that allows several updates per batch [10].
- **Invalid-action masking** corresponds to a valid policy gradient, and scales better than penalising invalid actions [11]. We use the MaskablePPO implementation in `sb3-contrib` 2.8.0, the companion package of Stable-Baselines3 [11, 12]: [11] supports the invalid-action-masking method, and [12] is the Stable-Baselines3 paper, which the package maintainers ask users to cite.

**Language models as context.**
- TinyLlama is a 1.1B-parameter model pretrained on about one trillion tokens for roughly three epochs [13].
- MiniLM distils self-attention to compress Transformers [14]. Sentence-BERT produces sentence embeddings comparable by cosine similarity [15]. The `all-MiniLM-L6-v2` encoder is a sentence-transformers model that starts from the pretrained `nreimers/MiniLM-L6-H384-uncased` checkpoint, is fine-tuned with a contrastive objective on more than one billion sentence pairs, and maps text to a 384-dimensional vector [19].
- Hallucination, meaning generated content unsupported by the source, is surveyed by Ji et al. [16].
- Retrieval-augmented generation grounds generation in an external, non-parametric memory [17].

Our grounded generation is a much simpler analogue: the trusted configuration is the only source, and deterministic rules check the output.

**Multiple testing.** We use Holm's sequentially rejective procedure [18] within each study's secondary family; there is no correction across studies.

---

