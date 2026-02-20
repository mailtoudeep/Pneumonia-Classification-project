This project is my Pneumonia Classification project. My goal at the start of the
project was to experiment with and build an intuition about image classification models. 
The project employs the ResNet-18 neural network which I fine-tuned in order to train
the network on identifying key characteristics from a Pneumonia dataset. The dataset
was Kaggle's chest x-ray dataset which comprised 5863 images. 

This data was augmented to improve the network's generalization. I froze the original image classification layers of the ResNet-18 network and replaced the final layer so that the network would perform a binary classification. The network resulted in fairly good results with the recall for Pneumonia being incredibly high at 95%. The model is also very cautious leading to a high percentage of normal x rays being marked as Pneumonia. This however is expected as the learning rate of 1e-5 in the training section made the model incredibly cautious during the learning phase in hopes of reducing false negatives in the output. Results from the evaluation can be found in results.txt. 

The dataset is excluded due to size, you can download the dataset from "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/versions/2?resource=download" and place it in the project folder and alter the default paths variable in evaluate.py and train.py to reflect the path where the data is located. Additionally make sure to download the requirements.txt file which includes all dependencies I used in the creation of this project. 