from sklearn.preprocessing import LabelEncoder

categories = ['red', 'blue', 'green', 'yellow', 'red', 'blue', 'green'] #catagorical data

label_encoder = LabelEncoder()  #creat a labelencoder

encoded_data = label_encoder.fit_transform(categories)  #fit_transform catagorical data


print("Original categories:", categories)
print("Encoded data:", encoded_data)   #disp orignal and encoded data


decoded_data = label_encoder.inverse_transform(encoded_data)
print("Decoded data:", decoded_data)   #taransform  encoded data back to orignal catagor.data
