def conv(h, w, cin, cout, k=3): return h * w * cin * cout * k * k
cnn = conv(299,299,1,16)+conv(299,299,16,32)+conv(149,149,32,64)+conv(74,74,64,128)+conv(37,37,128,256)+18*18*256*256+256*4
vgg, s, cin = 0, 299, 3
for cout, n in [(64,2),(128,2),(256,4),(512,4),(512,4)]:
    for _ in range(n): vgg += conv(s, s, cin, cout); cin = cout
    s //= 2
vgg += 9*9*512*256 + 256*4
print(f"CNN {cnn/1e9:.2f} G MACs | VGG-19 {vgg/1e9:.2f} G MACs | ratio {vgg/cnn:.1f}x")
