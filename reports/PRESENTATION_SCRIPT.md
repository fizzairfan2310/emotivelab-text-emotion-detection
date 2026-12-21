# Text Emotion Detection — presentation script

**Speaking time:** about 6–8 minutes. Read the quoted lines naturally; pause briefly at each graph or diagram.

## Slide 1 — Title

"Assalam-o-alaikum. Mera project **Text Emotion Detection** hai. Is mein hum short English text se six emotions—sadness, joy, love, anger, fear, aur surprise—predict karte hain. Main aaj dataset, preprocessing, model fine-tuning, evaluation, aur final app ka flow explain karungi."

## Slide 2 — Introduction

"User app mein ek sentence type karta hai. For example, *I was shocked to see my friends waiting at my house.* App is sentence ko process karke leading emotion **surprise** dikhati hai, saath baqi five emotions ke scores bhi. Is flow mein words tokenizer se guzarte hain, phir trained DistilBERT unka context samajh kar scores banata hai."

## Slide 3 — Literature Review

"Is project ki research foundation do sources hain. **CARER, 2018** text emotion recognition aur dataset ka context deta hai. **DistilBERT, 2019** ek compact pretrained transformer hai jo language patterns pehle se seekh chuka hota hai. Hum ne us pretrained knowledge ko apne six-emotion task ke liye fine-tune kiya."

## Slide 4 — Problem Statement

"Hamari research question hai: kya fine-tuned DistilBERT short English text ki emotion classification mein TF-IDF plus Logistic Regression baseline se better perform karta hai? Comparison fair rakhne ke liye dono algorithms ko same held-out test set par evaluate kiya. Challenge yeh hai ke classes uneven hain aur kuch sentences mein emotions overlap karte hain."

## Slide 5 — Methodology

"Pehle data inspect aur clean kiya. Phir **TF-IDF plus Logistic Regression** baseline train kiya. Main model ke liye DistilBERT tokenizer se text ko token IDs mein convert kiya aur pretrained model fine-tune kiya. Best checkpoint validation **macro F1** se choose hua, aur final performance sirf held-out test set par check ki. Preprocessing mein blanks, duplicates aur split overlap check kiye; negation aur punctuation preserve ki. Token length 128 tak truncate ki aur dynamic padding use ki."

## Slide 6 — NLP inside the app

"Yeh diagram clearly dikhata hai ke NLP app mein kahan kaam kar rahi hai. Streamlit se text aata hai. **Tokenizer** usay token IDs mein badalta hai. **DistilBERT encoder** context aur word relationships se representation banata hai. Phir naya **six-class classification head** six emotion scores nikalta hai. App leading emotion aur animation display karti hai. Fine-tuning mein pretrained encoder ke old weights aur new head ke weights dono update hue."

## Slide 7 — Algorithm and metrics

"Baseline algorithm TF-IDF features ke saath Logistic Regression hai. Main algorithm DistilBERT sequence classifier hai, jisay **AdamW optimizer** aur **cross-entropy loss** se train kiya. Learning rate **2e-5**, batch size **16**, gradient accumulation **2**, aur maximum **5 epochs** rakhe. Evaluation mein accuracy overall correct predictions batati hai, jabke macro F1 har class ko equal importance deta hai. Per-class scores aur confusion matrix specific mistakes dikhate hain."

## Slide 8 — Dataset Details

"Dataset mein originally **20,000** English messages thay: 16,000 train, 2,000 validation, aur 2,000 test. Quality checks ke baad **19,980** messages bachay—15,999 train, 1,995 validation, aur 1,986 test. Graph dikhata hai ke joy aur sadness common hain, jabke love aur surprise smaller classes hain. Isi liye macro F1 important hai."

## Slide 9 — Test Results

"Ab held-out test results dekhte hain. **TF-IDF baseline** ki accuracy **88.82%** aur macro F1 **0.845** thi. **Fine-tuned DistilBERT** ki accuracy **92.45%** aur macro F1 **0.883** hui. Yani baseline ke muqablay mein accuracy **3.63 percentage points** aur macro F1 approximately **0.038** improve hua. Yahan first score TF-IDF baseline ka hai; raw pretrained DistilBERT ka separate before score hum ne report nahi kiya."

## Slide 10 — Epochs and early stopping

"Validation macro F1 epoch 1 par **0.903**, epoch 2 par **0.915**, epoch 3 par **0.910**, aur epoch 4 par **0.909** tha. Best checkpoint **epoch 2** ka hai. Us ke baad do validation epochs mein improvement nahi aayi, is liye **early stopping patience 2** se training epoch 4 ke baad band hui aur best epoch 2 weights restore huay. Training loss kam hota raha, lekin model selection validation macro F1 par based thi."

## Slide 11 — Confusion matrix

"Confusion matrix mein rows true labels aur columns predicted labels hain. Diagonal numbers correct predictions hain. Model ne **40 love messages ko joy** aur **26 fear messages ko surprise** predict kiya. Is se pata chalta hai ke related emotions ke cues kabhi overlap karte hain. Overall score strong hai, lekin per-class errors dekhna zaroori hai."

## Slide 12 — App demo

"Yeh final Streamlit interface hai. User text likhta hai, saved tokenizer aur trained model inference chalate hain, aur app leading emotion ke saath all six scores show karti hai. Example screenshot mein sentence ko **surprise** predict kiya gaya hai. Animation result ko easy to read banati hai; actual prediction trained NLP model se aati hai."

## Slide 13 — Conclusion and limitations

"Conclusion yeh hai ke fine-tuned DistilBERT ne baseline se better performance di aur trained model ko working app mein use kiya. Limitations bhi hain: love aur joy jaise emotions overlap kar sakte hain; sarcasm aur mixed emotion difficult hain. Model short English text par train hua hai, is liye Urdu ya long passages ke results reliable assume nahi karne chahiye."

## Slide 14 — References

"Dataset ke liye DAIR.AI Emotion dataset card, emotion research ke liye Saravia et al. ka CARER paper, aur pretrained model ke liye Sanh et al. ka DistilBERT paper reference kiya. Project folder mein notebooks, saved metrics, graphs, confusion matrix, aur app code available hain. Thank you—I'm ready for questions."

## Short answers for likely viva questions

- **NLP app mein kahan hai?** "Text tokenizer se token IDs banta hai; DistilBERT context representation banata hai; six-class head emotion scores deta hai. UI sirf result display karti hai."
- **Old aur new weights kya hain?** "Pretrained DistilBERT encoder ke weights old hain. Six-class classification head newly initialized tha. Fine-tuning ne dono update kiye."
- **Which algorithm?** "Baseline TF-IDF plus Logistic Regression; main model DistilBERT sequence classification, AdamW optimization aur cross-entropy loss ke saath."
- **Why macro F1?** "Classes uneven hain; macro F1 har class ko equal weight deta hai."
- **Why stop after 4 epochs?** "Epoch 2 best validation macro F1 tha. Epochs 3 aur 4 improve nahi huay; patience 2 trigger hua aur epoch 2 checkpoint restore hua."
- **Before/after means what?** "Slide 9 baseline versus fine-tuned model comparison hai. Raw pretrained DistilBERT ka test score measure nahi kiya tha."
